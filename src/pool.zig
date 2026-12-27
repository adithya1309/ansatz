const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Atomic = std.atomic.Value;

// Pause iterations before a futex sleep: 1000 collapsed at 12+ threads, 3000 held (docs/benchmarks.md, P6).
const spin_iters = 3000;

const is_windows = builtin.os.tag == .windows;
const windows = std.os.windows;
const ProcessorInfo = extern struct { processor_mask: usize, relationship: u32, reserved: [5]u32 };
extern "kernel32" fn GetLogicalProcessorInformation(buffer: [*]ProcessorInfo, length: *u32) callconv(.winapi) c_int;
extern "kernel32" fn SetThreadAffinityMask(thread: windows.HANDLE, mask: usize) callconv(.winapi) usize;

pub fn coreMasks(buf: *[64]usize) []usize {
    if (!is_windows) return buf[0..0];
    var info: [256]ProcessorInfo = undefined;
    var len: u32 = @sizeOf(@TypeOf(info));
    if (GetLogicalProcessorInformation(&info, &len) == 0) return buf[0..0];
    var n: usize = 0;
    for (info[0 .. len / @sizeOf(ProcessorInfo)]) |e| {
        if (e.relationship != 0 or n == buf.len) continue;
        buf[n] = e.processor_mask;
        n += 1;
    }
    return buf[0..n];
}

threadlocal var pinned_pools: usize = 0;
threadlocal var unpinned_mask: usize = 0;

fn unpinCaller() void {
    assert(pinned_pools > 0);
    pinned_pools -= 1;
    if (pinned_pools == 0 and unpinned_mask != 0) _ = SetThreadAffinityMask(windows.GetCurrentThread(), unpinned_mask);
}

pub const Pool = struct {
    const Self = @This();
    const JobFn = *const fn (*const anyopaque, usize, usize) void;
    const Slot = struct { generation: Atomic(u32) align(std.atomic.cache_line) = .init(0) };

    io: Io,
    count: usize,
    threads: []std.Thread,
    slots: []Slot,
    pending: Atomic(u32) align(std.atomic.cache_line) = .init(0),
    shutdown: Atomic(bool) = .init(false),
    running: bool = false,
    job_fn: JobFn = undefined,
    job_ctx: *const anyopaque = undefined,
    job_workers: usize = 0,
    masks: []usize = &.{},

    pub fn init(allocator: Allocator, io: Io, count: usize) (Allocator.Error || std.Thread.SpawnError)!*Self {
        assert(count >= 1 and count <= std.math.maxInt(u32));
        const self = try allocator.create(Self);
        errdefer allocator.destroy(self);
        const spawn_count = count - 1;
        const slots = try allocator.alloc(Slot, spawn_count);
        errdefer allocator.free(slots);
        const threads = try allocator.alloc(std.Thread, spawn_count);
        errdefer allocator.free(threads);
        @memset(slots, .{});
        self.* = .{ .io = io, .count = count, .threads = threads, .slots = slots };
        // One thread per physical core when the pool fits; above that the OS schedules (docs/benchmarks.md, Q4).
        var core_buf: [64]usize = undefined;
        const cores = coreMasks(&core_buf);
        if (is_windows and count <= cores.len) {
            self.masks = try allocator.alloc(usize, count);
            for (self.masks, cores[0..count]) |*m, core| m.* = core & (~core +% 1);
            if (pinned_pools == 0) unpinned_mask = SetThreadAffinityMask(windows.GetCurrentThread(), self.masks[0]);
            pinned_pools += 1;
        }
        errdefer if (is_windows and self.masks.len > 0) {
            unpinCaller();
            allocator.free(self.masks);
        };
        var spawned: usize = 0;
        errdefer self.stop(spawned);
        while (spawned < spawn_count) : (spawned += 1) {
            threads[spawned] = try std.Thread.spawn(.{}, worker, .{ self, spawned + 1 });
        }
        return self;
    }

    pub fn deinit(self: *Self, allocator: Allocator) void {
        self.stop(self.threads.len);
        if (is_windows and self.masks.len > 0) {
            unpinCaller();
            allocator.free(self.masks);
        }
        allocator.free(self.threads);
        allocator.free(self.slots);
        allocator.destroy(self);
    }

    pub fn size(self: *const Self) usize {
        return self.count;
    }

    pub fn run(self: *Self, workers: usize, ctx: anytype, comptime f: fn (@TypeOf(ctx), usize, usize) void) void {
        assert(workers >= 1 and workers <= self.count);
        if (workers == 1) return f(ctx, 0, 1);
        const Ctx = @TypeOf(ctx);
        const Erased = struct {
            fn call(p: *const anyopaque, i: usize, n: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(p));
                f(c.*, i, n);
            }
        };
        assert(!self.running);
        self.running = true;
        defer self.running = false;
        self.job_fn = Erased.call;
        self.job_ctx = &ctx;
        self.job_workers = workers;
        self.pending.store(@intCast(workers - 1), .monotonic);
        for (self.slots[0 .. workers - 1]) |*s| {
            _ = s.generation.fetchAdd(1, .release);
            self.io.futexWake(u32, &s.generation.raw, 1);
        }
        f(ctx, 0, workers);
        while (true) {
            const p = self.pending.load(.acquire);
            if (p == 0) break;
            self.waitWhile(&self.pending, p);
        }
    }

    fn waitWhile(self: *Self, ptr: *Atomic(u32), value: u32) void {
        for (0..spin_iters) |_| {
            if (ptr.load(.acquire) != value) return;
            std.atomic.spinLoopHint();
        }
        while (ptr.load(.acquire) == value) self.io.futexWaitUncancelable(u32, &ptr.raw, value);
    }

    fn worker(self: *Self, index: usize) void {
        if (is_windows and self.masks.len > 0) _ = SetThreadAffinityMask(windows.GetCurrentThread(), self.masks[index]);
        const slot = &self.slots[index - 1];
        var seen: u32 = 0;
        while (true) {
            self.waitWhile(&slot.generation, seen);
            seen = slot.generation.load(.acquire);
            if (self.shutdown.load(.acquire)) return;
            self.job_fn(self.job_ctx, index, self.job_workers);
            if (self.pending.fetchSub(1, .acq_rel) == 1) self.io.futexWake(u32, &self.pending.raw, 1);
        }
    }

    fn stop(self: *Self, spawned: usize) void {
        self.shutdown.store(true, .release);
        for (self.slots[0..spawned]) |*s| {
            _ = s.generation.fetchAdd(1, .release);
            self.io.futexWake(u32, &s.generation.raw, 1);
        }
        for (self.threads[0..spawned]) |t| t.join();
    }
};

const testing = std.testing;

const CountCtx = struct {
    hits: []Atomic(u32),
    bad: *Atomic(u32),

    fn call(c: CountCtx, i: usize, n: usize) void {
        if (n != c.hits.len) _ = c.bad.fetchAdd(1, .monotonic);
        _ = c.hits[i].fetchAdd(1, .monotonic);
    }
};

fn expectEachIndexOnce(pool: *Pool, workers: usize, rounds: u32) !void {
    var hits: [16]Atomic(u32) = undefined;
    for (&hits) |*h| h.* = .init(0);
    var bad: Atomic(u32) = .init(0);

    for (0..rounds) |_| pool.run(workers, CountCtx{ .hits = hits[0..workers], .bad = &bad }, CountCtx.call);

    for (hits[0..workers]) |h| try testing.expectEqual(rounds, h.load(.monotonic));
    for (hits[workers..]) |h| try testing.expectEqual(0, h.load(.monotonic));
    try testing.expectEqual(0, bad.load(.monotonic));
}

test "pool runs every worker index exactly once per job" {
    for ([_]usize{ 1, 2, 3, 7, 16 }) |count| {
        const pool = try Pool.init(testing.allocator, testing.io, count);
        defer pool.deinit(testing.allocator);

        try expectEachIndexOnce(pool, count, 3);
        try expectEachIndexOnce(pool, (count + 1) / 2, 3);
    }
}

test "pool survives many back-to-back jobs without lost wake-ups" {
    const pool = try Pool.init(testing.allocator, testing.io, 8);
    defer pool.deinit(testing.allocator);

    try expectEachIndexOnce(pool, 8, 1000);
}

test "pool shuts down cleanly without running a job" {
    const pool = try Pool.init(testing.allocator, testing.io, 4);

    pool.deinit(testing.allocator);
}

fn initPool(allocator: Allocator) !void {
    const pool = try Pool.init(allocator, testing.io, 3);
    pool.deinit(allocator);
}

test "allocation failure in Pool.init leaks nothing" {
    try testing.checkAllAllocationFailures(testing.allocator, initPool, .{});
}

test "pools that fit on the physical cores pin one thread per core and restore the caller" {
    var buf: [64]usize = undefined;
    const cores = coreMasks(&buf);
    const pool = try Pool.init(testing.allocator, testing.io, @max(1, cores.len));

    try expectEachIndexOnce(pool, pool.size(), 50);
    for (pool.masks, 0..) |m, i| {
        try testing.expectEqual(1, @popCount(m));
        try testing.expect(m & cores[i] != 0);
    }
    pool.deinit(testing.allocator);
}

test "freeing overlapping pools in creation order restores the caller's affinity" {
    if (!is_windows) return error.SkipZigTest;
    var buf: [64]usize = undefined;
    const cores = coreMasks(&buf);
    if (cores.len < 3) return error.SkipZigTest;
    var all: usize = 0;
    for (cores) |c| all |= c;
    const thread = windows.GetCurrentThread();
    const original = SetThreadAffinityMask(thread, all);

    const first = try Pool.init(testing.allocator, testing.io, 2);
    const second = try Pool.init(testing.allocator, testing.io, 3);
    first.deinit(testing.allocator);
    second.deinit(testing.allocator);

    const after = SetThreadAffinityMask(thread, original);
    try testing.expectEqual(all, after);
}

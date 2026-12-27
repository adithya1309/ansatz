const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

pub const max_rank = 8;

pub const ShapeError = error{ RankTooLarge, Overflow };

fn checkedSize(shape: []const usize) ShapeError!usize {
    if (shape.len > max_rank) return error.RankTooLarge;
    var n: usize = 1;
    for (shape) |d| n = try std.math.mul(usize, n, d);
    return n;
}

fn contiguousStrides(shape: []const usize) ShapeError![max_rank]usize {
    if (shape.len > max_rank) return error.RankTooLarge;
    var strides: [max_rank]usize = @splat(0);
    var s: usize = 1;
    var k = shape.len;
    while (k > 0) {
        k -= 1;
        strides[k] = s;
        s = try std.math.mul(usize, s, shape[k]);
    }
    return strides;
}

fn padShape(shape: []const usize) [max_rank]usize {
    var out: [max_rank]usize = @splat(0);
    @memcpy(out[0..shape.len], shape);
    return out;
}

pub fn broadcastShape(a: []const usize, b: []const usize, out: *[max_rank]usize) (ShapeError || error{ShapeMismatch})![]usize {
    const rank = @max(a.len, b.len);
    if (rank > max_rank) return error.RankTooLarge;
    for (0..rank) |k| {
        const da = if (k < a.len) a[a.len - 1 - k] else 1;
        const db = if (k < b.len) b[b.len - 1 - k] else 1;
        if (da != db and da != 1 and db != 1) return error.ShapeMismatch;
        out[rank - 1 - k] = if (da == 1) db else da;
    }
    _ = try checkedSize(out[0..rank]);
    return out[0..rank];
}

pub const Tensor = struct {
    data: []align(64) f64,
    rank: u8,
    shape: [max_rank]usize,

    pub fn init(allocator: Allocator, shape: []const usize) (ShapeError || Allocator.Error)!Tensor {
        const n = try checkedSize(shape);
        _ = try contiguousStrides(shape);
        const data = try allocator.alignedAlloc(f64, .fromByteUnits(64), n);
        return .{ .data = data, .rank = @intCast(shape.len), .shape = padShape(shape) };
    }

    pub fn full(allocator: Allocator, shape: []const usize, value: f64) (ShapeError || Allocator.Error)!Tensor {
        const t = try init(allocator, shape);
        @memset(t.data, value);
        return t;
    }

    pub fn zeros(allocator: Allocator, shape: []const usize) (ShapeError || Allocator.Error)!Tensor {
        return full(allocator, shape, 0);
    }

    pub fn fromSlice(allocator: Allocator, shape: []const usize, values: []const f64) (ShapeError || Allocator.Error || error{ShapeMismatch})!Tensor {
        if (try checkedSize(shape) != values.len) return error.ShapeMismatch;
        const t = try init(allocator, shape);
        @memcpy(t.data, values);
        return t;
    }

    pub fn deinit(self: *Tensor, allocator: Allocator) void {
        allocator.free(self.data);
        self.* = undefined;
    }

    pub fn view(self: *const Tensor) View {
        return .{
            .data = self.data,
            .offset = 0,
            .rank = self.rank,
            .shape = self.shape,
            .strides = contiguousStrides(self.shape[0..self.rank]) catch unreachable,
        };
    }
};

pub const View = struct {
    data: []f64,
    offset: usize,
    rank: u8,
    shape: [max_rank]usize,
    strides: [max_rank]usize,

    pub fn fromSlice(data: []f64, shape: []const usize) (ShapeError || error{ShapeMismatch})!View {
        if (try checkedSize(shape) != data.len) return error.ShapeMismatch;
        return .{
            .data = data,
            .offset = 0,
            .rank = @intCast(shape.len),
            .shape = padShape(shape),
            .strides = try contiguousStrides(shape),
        };
    }

    pub fn dims(self: *const View) []const usize {
        return self.shape[0..self.rank];
    }

    pub fn steps(self: *const View) []const usize {
        return self.strides[0..self.rank];
    }

    pub fn size(self: View) usize {
        var n: usize = 1;
        for (self.shape[0..self.rank]) |d| n *= d;
        return n;
    }

    pub fn isContiguous(self: View) bool {
        if (self.size() == 0) return true;
        var expected: usize = 1;
        var k: usize = self.rank;
        while (k > 0) {
            k -= 1;
            if (self.shape[k] == 1) continue;
            if (self.strides[k] != expected) return false;
            expected *= self.shape[k];
        }
        return true;
    }

    pub fn isWritable(self: View) bool {
        if (self.size() == 0) return true;
        for (self.shape[0..self.rank], self.strides[0..self.rank]) |d, s| {
            if (s == 0 and d > 1) return false;
        }
        return true;
    }

    fn offsetOf(self: View, idx: []const usize) usize {
        assert(idx.len == self.rank);
        var off = self.offset;
        for (idx, self.shape[0..self.rank], self.strides[0..self.rank]) |i, d, s| {
            assert(i < d);
            off += i * s;
        }
        return off;
    }

    pub fn at(self: View, idx: []const usize) f64 {
        return self.data[self.offsetOf(idx)];
    }

    pub fn set(self: View, idx: []const usize, value: f64) void {
        assert(self.isWritable());
        self.data[self.offsetOf(idx)] = value;
    }

    pub fn slice(self: View, axis: usize, start: usize, end: usize, step: usize) error{ InvalidAxis, InvalidSlice }!View {
        if (axis >= self.rank) return error.InvalidAxis;
        if (step == 0 or start > end or end > self.shape[axis]) return error.InvalidSlice;
        const span = end - start;
        const len = span / step + @intFromBool(span % step != 0);
        var out = self;
        if (len > 0) out.offset += start * self.strides[axis];
        if (len > 1) out.strides[axis] *= step;
        out.shape[axis] = len;
        return out;
    }

    pub fn select(self: View, axis: usize, index: usize) error{InvalidAxis}!View {
        if (axis >= self.rank) return error.InvalidAxis;
        assert(index < self.shape[axis]);
        var out = self;
        out.offset += index * self.strides[axis];
        std.mem.copyForwards(usize, out.shape[axis .. self.rank - 1], self.shape[axis + 1 .. self.rank]);
        std.mem.copyForwards(usize, out.strides[axis .. self.rank - 1], self.strides[axis + 1 .. self.rank]);
        out.rank -= 1;
        out.shape[out.rank] = 0;
        out.strides[out.rank] = 0;
        return out;
    }

    pub fn permute(self: View, axes: []const usize) error{InvalidAxis}!View {
        if (axes.len != self.rank) return error.InvalidAxis;
        var seen: [max_rank]bool = @splat(false);
        var out = self;
        for (axes, 0..) |a, k| {
            if (a >= self.rank or seen[a]) return error.InvalidAxis;
            seen[a] = true;
            out.shape[k] = self.shape[a];
            out.strides[k] = self.strides[a];
        }
        return out;
    }

    pub fn transpose(self: View) error{InvalidAxis}!View {
        if (self.rank < 2) return error.InvalidAxis;
        var out = self;
        std.mem.swap(usize, &out.shape[self.rank - 2], &out.shape[self.rank - 1]);
        std.mem.swap(usize, &out.strides[self.rank - 2], &out.strides[self.rank - 1]);
        return out;
    }

    pub fn reshape(self: View, shape: []const usize) (ShapeError || error{ ShapeMismatch, NotContiguous })!View {
        if (try checkedSize(shape) != self.size()) return error.ShapeMismatch;
        if (!self.isContiguous()) return error.NotContiguous;
        var out = self;
        out.rank = @intCast(shape.len);
        out.shape = padShape(shape);
        out.strides = try contiguousStrides(shape);
        return out;
    }

    pub fn merge(self: View, groups: []const usize) error{ ShapeMismatch, NotContiguous }!View {
        var total: usize = 0;
        for (groups) |g| total += g;
        if (total != self.rank or groups.len > max_rank) return error.ShapeMismatch;
        var out = self;
        out.rank = @intCast(groups.len);
        out.shape = @splat(0);
        out.strides = @splat(0);
        var axis: usize = 0;
        for (groups, 0..) |g, k| {
            var dim: usize = 1;
            for (self.shape[axis .. axis + g]) |d| dim *= d;
            var stride: usize = 1;
            var expected: ?usize = null;
            var t = axis + g;
            while (dim != 0 and t > axis) {
                t -= 1;
                const d = self.shape[t];
                if (d == 1) continue;
                if (expected) |e| {
                    if (self.strides[t] != e) return error.NotContiguous;
                } else stride = self.strides[t];
                expected = self.strides[t] * d;
            }
            out.shape[k] = dim;
            out.strides[k] = if (dim == 0) 0 else stride;
            axis += g;
        }
        return out;
    }

    pub fn broadcastTo(self: View, shape: []const usize) (ShapeError || error{ShapeMismatch})!View {
        var buf: [max_rank]usize = undefined;
        if (!std.mem.eql(usize, try broadcastShape(self.dims(), shape, &buf), shape)) return error.ShapeMismatch;
        const lead = shape.len - self.rank;
        var out = self;
        out.rank = @intCast(shape.len);
        out.shape = padShape(shape);
        out.strides = @splat(0);
        for (self.shape[0..self.rank], self.strides[0..self.rank], 0..) |d, s, k| {
            if (d == shape[lead + k]) out.strides[lead + k] = s;
        }
        return out;
    }

    fn addressSpan(self: View) ?[2]usize {
        if (self.size() == 0) return null;
        var last = self.offset;
        for (self.shape[0..self.rank], self.strides[0..self.rank]) |d, s| last += (d - 1) * s;
        const base = @intFromPtr(self.data.ptr);
        return .{ base + self.offset * @sizeOf(f64), base + last * @sizeOf(f64) };
    }

    pub fn sameLayout(a: View, b: View) bool {
        return a.data.ptr == b.data.ptr and a.offset == b.offset and a.rank == b.rank and
            std.mem.eql(usize, a.dims(), b.dims()) and std.mem.eql(usize, a.steps(), b.steps());
    }

    fn latticeBlock(v: View, big: usize, small: usize) ?[5]usize {
        var h = v.shape[0];
        var w = v.shape[1];
        if (v.strides[0] == small and v.strides[1] == big) {
            std.mem.swap(usize, &h, &w);
        } else if (v.strides[0] != big or v.strides[1] != small) return null;
        const rem = v.offset % big;
        if (rem + (w - 1) * small >= big) return null;
        const c0 = rem / small;
        const r0 = v.offset / big;
        return .{ rem % small, r0, r0 + h, c0, c0 + w };
    }

    // Blocks of one strided matrix (including transposed blocks) are compared exactly; anything else by address span.
    pub fn overlaps(a: View, b: View) bool {
        const sa = a.addressSpan() orelse return false;
        const sb = b.addressSpan() orelse return false;
        if (a.rank == 2 and b.rank == 2 and a.data.ptr == b.data.ptr) {
            const big = @max(a.strides[0], a.strides[1]);
            const small = @min(a.strides[0], a.strides[1]);
            if (small > 0 and big > small) {
                if (latticeBlock(a, big, small)) |ra| {
                    if (latticeBlock(b, big, small)) |rb| return ra[0] == rb[0] and ra[1] < rb[2] and rb[1] < ra[2] and ra[3] < rb[4] and rb[3] < ra[4];
                }
            }
        }
        return sa[0] <= sb[1] and sb[0] <= sa[1];
    }

    pub fn copyToReference(self: View, dst: View) error{ShapeMismatch}!void {
        if (!std.mem.eql(usize, self.dims(), dst.dims())) return error.ShapeMismatch;
        assert(dst.isWritable());
        if (sameLayout(self, dst)) return;
        assert(!overlaps(self, dst));
        var it = StridedIter(2).init(.{ self, dst });
        while (it.next()) |off| dst.data[off[1]] = self.data[off[0]];
    }

    pub fn copyTo(self: View, dst: View) error{ShapeMismatch}!void {
        if (!std.mem.eql(usize, self.dims(), dst.dims())) return error.ShapeMismatch;
        assert(dst.isWritable());
        if (sameLayout(self, dst)) return;
        assert(!overlaps(self, dst));
        const n = self.size();
        if (n == 0) return;
        if (self.isContiguous() and dst.isContiguous()) {
            @memcpy(dst.data[dst.offset..][0..n], self.data[self.offset..][0..n]);
            return;
        }
        var rows = RowIter(2).init(.{ self, dst });
        const len = rows.len;
        const ss = rows.strides[0];
        const sd = rows.strides[1];
        const unit = std.mem.allEqual(usize, &rows.strides, 1);
        while (rows.next()) |o| {
            if (unit) {
                @memcpy(dst.data[o[1]..][0..len], self.data[o[0]..][0..len]);
            } else {
                for (0..len) |j| dst.data[o[1] + j * sd] = self.data[o[0] + j * ss];
            }
        }
    }

    pub fn clone(self: View, allocator: Allocator) (ShapeError || Allocator.Error)!Tensor {
        const t = try Tensor.init(allocator, self.dims());
        self.copyTo(t.view()) catch unreachable;
        return t;
    }
};

pub fn RowIter(comptime n: usize) type {
    return struct {
        rows: StridedIter(n),
        len: usize,
        strides: [n]usize,

        pub fn init(views: [n]View) @This() {
            assert(views[0].size() > 0);
            const rank = views[0].rank;
            if (rank == 0) return .{ .rows = StridedIter(n).init(views), .len = 1, .strides = @splat(0) };
            var heads: [n]View = undefined;
            var strides: [n]usize = undefined;
            for (views, &heads, &strides) |v, *h, *s| {
                s.* = v.strides[rank - 1];
                h.* = v.select(rank - 1, 0) catch unreachable;
            }
            return .{ .rows = StridedIter(n).init(heads), .len = views[0].shape[rank - 1], .strides = strides };
        }

        pub fn next(self: *@This()) ?[n]usize {
            return self.rows.next();
        }
    };
}

pub fn StridedIter(comptime n: usize) type {
    return struct {
        const Self = @This();

        rank: u8,
        shape: [max_rank]usize,
        strides: [n][max_rank]usize,
        idx: [max_rank]usize,
        offsets: [n]usize,
        remaining: usize,

        pub fn init(views: [n]View) Self {
            var self: Self = .{
                .rank = views[0].rank,
                .shape = views[0].shape,
                .strides = undefined,
                .idx = @splat(0),
                .offsets = undefined,
                .remaining = views[0].size(),
            };
            for (views, 0..) |v, j| {
                assert(std.mem.eql(usize, v.dims(), views[0].dims()));
                self.strides[j] = v.strides;
                self.offsets[j] = v.offset;
            }
            return self;
        }

        pub fn next(self: *Self) ?[n]usize {
            if (self.remaining == 0) return null;
            self.remaining -= 1;
            const current = self.offsets;
            var k: usize = self.rank;
            while (k > 0) {
                k -= 1;
                self.idx[k] += 1;
                for (&self.offsets, self.strides) |*o, s| o.* += s[k];
                if (self.idx[k] < self.shape[k]) break;
                for (&self.offsets, self.strides) |*o, s| o.* -= s[k] * self.shape[k];
                self.idx[k] = 0;
            }
            return current;
        }
    };
}

const testing = std.testing;

fn iota(allocator: Allocator, shape: []const usize) !Tensor {
    const t = try Tensor.init(allocator, shape);
    for (t.data, 0..) |*x, i| x.* = @floatFromInt(i);
    return t;
}

fn expectViewEquals(expected: []const f64, v: View) !void {
    var it = StridedIter(1).init(.{v});
    var i: usize = 0;
    while (it.next()) |off| : (i += 1) try testing.expectEqual(expected[i], v.data[off[0]]);
    try testing.expectEqual(expected.len, i);
}

test "contiguous strides and offsets for [2,3,4]" {
    var t = try iota(testing.allocator, &.{ 2, 3, 4 });
    defer t.deinit(testing.allocator);

    const v = t.view();

    try testing.expectEqualSlices(usize, &.{ 12, 4, 1 }, v.steps());
    try testing.expectEqual(24, v.size());
    for (0..2) |i| {
        for (0..3) |j| {
            for (0..4) |k| {
                try testing.expectEqual(@as(f64, @floatFromInt(12 * i + 4 * j + k)), v.at(&.{ i, j, k }));
            }
        }
    }
}

test "shape overflow and rank limit are rejected" {
    const big: usize = 1 << 40;

    try testing.expectError(error.Overflow, Tensor.init(testing.allocator, &.{ big, big }));
    try testing.expectError(error.Overflow, Tensor.init(testing.allocator, &.{ 0, big, big }));
    try testing.expectError(error.RankTooLarge, Tensor.init(testing.allocator, &.{ 1, 1, 1, 1, 1, 1, 1, 1, 1 }));
}

test "set then at round-trips" {
    var t = try Tensor.zeros(testing.allocator, &.{ 3, 4 });
    defer t.deinit(testing.allocator);
    const v = t.view();

    v.set(&.{ 2, 1 }, 7.5);

    try testing.expectEqual(7.5, v.at(&.{ 2, 1 }));
    try testing.expectEqual(7.5, t.data[9]);
}

test "transpose twice is identity and transposed reads swap indices" {
    var t = try iota(testing.allocator, &.{ 2, 3 });
    defer t.deinit(testing.allocator);
    const v = t.view();

    const vt = try v.transpose();
    const vtt = try vt.transpose();

    try testing.expectEqualSlices(usize, &.{ 3, 2 }, vt.dims());
    try testing.expect(!vt.isContiguous());
    try expectViewEquals(&.{ 0, 3, 1, 4, 2, 5 }, vt);
    try testing.expect(View.sameLayout(v, vtt));
    try testing.expectError(error.InvalidAxis, (try v.select(0, 0)).transpose());
}

test "permute followed by its inverse is identity" {
    var t = try iota(testing.allocator, &.{ 2, 3, 4 });
    defer t.deinit(testing.allocator);
    const v = t.view();

    const p = try v.permute(&.{ 2, 0, 1 });
    const back = try p.permute(&.{ 1, 2, 0 });

    try testing.expectEqualSlices(usize, &.{ 4, 2, 3 }, p.dims());
    try testing.expectEqual(v.at(&.{ 1, 2, 3 }), p.at(&.{ 3, 1, 2 }));
    try testing.expect(View.sameLayout(v, back));
    try testing.expectError(error.InvalidAxis, v.permute(&.{ 0, 0, 1 }));
    try testing.expectError(error.InvalidAxis, v.permute(&.{ 0, 1 }));
    try testing.expectError(error.InvalidAxis, v.permute(&.{ 0, 1, 3 }));
}

test "slice with step, slice of transpose, and select" {
    var t = try iota(testing.allocator, &.{ 4, 5 });
    defer t.deinit(testing.allocator);
    const v = t.view();

    const cols = try v.slice(1, 1, 5, 2);
    const rows_of_t = try (try v.transpose()).slice(1, 0, 4, 3);
    const row = try v.select(0, 2);
    const col = try v.select(1, 4);

    try testing.expectEqualSlices(usize, &.{ 4, 2 }, cols.dims());
    try expectViewEquals(&.{ 1, 3, 6, 8, 11, 13, 16, 18 }, cols);
    try testing.expectEqualSlices(usize, &.{ 5, 2 }, rows_of_t.dims());
    try expectViewEquals(&.{ 0, 15, 1, 16, 2, 17, 3, 18, 4, 19 }, rows_of_t);
    try expectViewEquals(&.{ 10, 11, 12, 13, 14 }, row);
    try expectViewEquals(&.{ 4, 9, 14, 19 }, col);
    try testing.expectEqual(0, (try v.slice(0, 2, 2, 1)).size());
    try testing.expectError(error.InvalidSlice, v.slice(0, 3, 2, 1));
    try testing.expectError(error.InvalidSlice, v.slice(0, 0, 5, 1));
    try testing.expectError(error.InvalidSlice, v.slice(0, 0, 4, 0));
    try testing.expectError(error.InvalidAxis, v.slice(2, 0, 1, 1));
}

test "slice writes alias the parent buffer" {
    var t = try Tensor.zeros(testing.allocator, &.{ 3, 3 });
    defer t.deinit(testing.allocator);

    const diag_block = try (try t.view().slice(0, 1, 3, 1)).slice(1, 1, 3, 1);
    diag_block.set(&.{ 1, 1 }, 9);

    try testing.expectEqual(9, t.data[8]);
}

test "reshape requires contiguity; clone then reshape works" {
    var t = try iota(testing.allocator, &.{ 2, 3 });
    defer t.deinit(testing.allocator);
    const vt = try t.view().transpose();

    const r = try t.view().reshape(&.{ 3, 2 });
    const failed = vt.reshape(&.{6});
    var c = try vt.clone(testing.allocator);
    defer c.deinit(testing.allocator);
    const flat = try c.view().reshape(&.{6});

    try testing.expectEqual(t.data[5], r.at(&.{ 2, 1 }));
    try testing.expectError(error.NotContiguous, failed);
    try testing.expectEqualSlices(f64, &.{ 0, 3, 1, 4, 2, 5 }, c.data);
    try expectViewEquals(&.{ 0, 3, 1, 4, 2, 5 }, flat);
    try testing.expectError(error.ShapeMismatch, t.view().reshape(&.{4}));
}

test "broadcastTo uses zero strides and is not writable" {
    var t = try iota(testing.allocator, &.{ 3, 1 });
    defer t.deinit(testing.allocator);

    const b = try t.view().broadcastTo(&.{ 2, 3, 4 });

    try testing.expectEqualSlices(usize, &.{ 0, 1, 0 }, b.steps());
    try testing.expect(!b.isWritable());
    try testing.expectEqual(2, b.at(&.{ 1, 2, 3 }));
    try testing.expectError(error.ShapeMismatch, t.view().broadcastTo(&.{ 2, 4 }));
    try testing.expectError(error.ShapeMismatch, t.view().broadcastTo(&.{3}));
}

test "copyTo between contiguous and non-contiguous views" {
    var src = try iota(testing.allocator, &.{ 2, 3 });
    defer src.deinit(testing.allocator);
    var dst = try Tensor.zeros(testing.allocator, &.{ 3, 2 });
    defer dst.deinit(testing.allocator);
    var back = try Tensor.zeros(testing.allocator, &.{ 2, 3 });
    defer back.deinit(testing.allocator);

    try (try src.view().transpose()).copyTo(dst.view());
    try dst.view().copyTo(try back.view().transpose());

    try testing.expectEqualSlices(f64, &.{ 0, 3, 1, 4, 2, 5 }, dst.data);
    try testing.expectEqualSlices(f64, src.data, back.data);
    try testing.expectError(error.ShapeMismatch, src.view().copyTo(dst.view()));
}

test "View.fromSlice wraps caller memory without owning it" {
    var buf = [_]f64{ 1, 2, 3, 4, 5, 6 };

    const v = try View.fromSlice(&buf, &.{ 2, 3 });
    v.set(&.{ 1, 0 }, 40);

    try testing.expectEqual(40, buf[3]);
    try testing.expectEqual(6, v.at(&.{ 1, 2 }));
    try testing.expectError(error.ShapeMismatch, View.fromSlice(&buf, &.{ 2, 2 }));
}

test "rank-0 and zero-size tensors" {
    var scalar = try Tensor.full(testing.allocator, &.{}, 3.5);
    defer scalar.deinit(testing.allocator);
    var empty = try Tensor.zeros(testing.allocator, &.{ 3, 0, 2 });
    defer empty.deinit(testing.allocator);
    var empty_dst = try Tensor.zeros(testing.allocator, &.{ 3, 0, 2 });
    defer empty_dst.deinit(testing.allocator);

    const s = scalar.view();
    const e = empty.view();

    try testing.expectEqual(1, s.size());
    try testing.expectEqual(3.5, s.at(&.{}));
    try testing.expect(s.isContiguous());
    try testing.expectEqual(0, e.size());
    try testing.expect(e.isContiguous());
    try e.copyTo(empty_dst.view());
    try testing.expectEqual(0, (try e.reshape(&.{ 0, 7 })).size());
}

test "fromSlice validates length" {
    var t = try Tensor.fromSlice(testing.allocator, &.{ 2, 2 }, &.{ 1, 2, 3, 4 });
    defer t.deinit(testing.allocator);

    try testing.expectEqual(3, t.view().at(&.{ 1, 0 }));
    try testing.expectError(error.ShapeMismatch, Tensor.fromSlice(testing.allocator, &.{ 2, 2 }, &.{ 1, 2, 3 }));
}

test "overlap detection" {
    var t = try iota(testing.allocator, &.{ 4, 4 });
    defer t.deinit(testing.allocator);
    const v = t.view();

    const top = try v.slice(0, 0, 2, 1);
    const bottom = try v.slice(0, 2, 4, 1);

    try testing.expect(!View.overlaps(top, bottom));
    try testing.expect(View.overlaps(v, top));
}

test "overlap is exact for 2-D blocks of one matrix, including transposed blocks" {
    var t = try iota(testing.allocator, &.{ 6, 6 });
    defer t.deinit(testing.allocator);
    const v = t.view();
    const left = try (try v.slice(0, 2, 6, 1)).slice(1, 0, 2, 1);
    const right = try (try v.slice(0, 2, 6, 1)).slice(1, 2, 6, 1);
    const top_right = try (try v.slice(0, 0, 2, 1)).slice(1, 2, 6, 1);
    const corner = try (try v.slice(0, 1, 3, 1)).slice(1, 1, 3, 1);

    const disjoint = [_]bool{ View.overlaps(left, right), View.overlaps(top_right, right), View.overlaps(try left.transpose(), right), View.overlaps(top_right, try (try v.slice(0, 2, 6, 1)).slice(1, 0, 2, 1)) };
    const touching = [_]bool{ View.overlaps(corner, left), View.overlaps(corner, top_right), View.overlaps(try corner.transpose(), corner), View.overlaps(v, right) };

    try testing.expectEqualSlices(bool, &.{ false, false, false, false }, &disjoint);
    try testing.expectEqualSlices(bool, &.{ true, true, true, true }, &touching);
}

test "overlap is exact for blocks of a column-strided matrix" {
    var t = try iota(testing.allocator, &.{ 4, 8 });
    defer t.deinit(testing.allocator);
    const even = try t.view().slice(1, 0, 8, 2);
    const odd = try t.view().slice(1, 1, 8, 2);
    const even_left = try even.slice(1, 0, 1, 1);
    const even_right = try even.slice(1, 1, 4, 1);
    const odd_col = try (try odd.slice(1, 0, 1, 1)).slice(0, 1, 3, 1);

    const results = [_]bool{ View.overlaps(even, odd), View.overlaps(even_left, even_right), View.overlaps(odd_col, odd), View.overlaps(try even_right.transpose(), even) };

    try testing.expectEqualSlices(bool, &.{ false, false, true, true }, &results);
}

test "overlap is exact for column blocks when the row stride is not a multiple of the column stride" {
    var t = try iota(testing.allocator, &.{ 4, 7 });
    defer t.deinit(testing.allocator);
    const v = try t.view().slice(1, 0, 7, 2);
    const left = try v.slice(1, 0, 2, 1);
    const right = try v.slice(1, 2, 4, 1);
    const lower_right = try (try v.slice(0, 2, 4, 1)).slice(1, 2, 4, 1);

    const results = [_]bool{ View.overlaps(left, right), View.overlaps(try left.transpose(), right), View.overlaps(lower_right, right), View.overlaps(lower_right, left) };

    try testing.expectEqualSlices(bool, &.{ false, false, true, false }, &results);
}

test "merge collapses compatible axis runs without copying" {
    var t = try iota(testing.allocator, &.{ 2, 3, 1, 4 });
    defer t.deinit(testing.allocator);

    const flat = try t.view().merge(&.{ 2, 2 });
    const lead = try t.view().merge(&.{ 0, 4 });
    const swapped = try t.view().permute(&.{ 1, 0, 2, 3 });
    const sliced = try t.view().slice(3, 0, 4, 2);

    try testing.expectEqualSlices(usize, &.{ 6, 4 }, flat.dims());
    try testing.expectEqualSlices(usize, &.{ 4, 1 }, flat.steps());
    try testing.expectEqualSlices(usize, &.{ 1, 24 }, lead.dims());
    try testing.expectEqual(t.data.ptr, flat.data.ptr);
    try testing.expectEqual(17, flat.at(&.{ 4, 1 }));
    try testing.expectError(error.NotContiguous, swapped.merge(&.{ 2, 2 }));
    try testing.expectEqualSlices(usize, &.{ 2, 3, 2 }, (try sliced.merge(&.{ 1, 2, 1 })).dims());
    try testing.expectError(error.ShapeMismatch, t.view().merge(&.{ 2, 1 }));
}

test "copyTo matches the reference on every layout" {
    var src = try iota(testing.allocator, &.{ 6, 10, 7 });
    defer src.deinit(testing.allocator);
    var row = try iota(testing.allocator, &.{7});
    defer row.deinit(testing.allocator);
    var dst_buf = try Tensor.zeros(testing.allocator, &.{ 10, 10, 14 });
    defer dst_buf.deinit(testing.allocator);
    var ref_buf = try Tensor.zeros(testing.allocator, &.{ 10, 10, 14 });
    defer ref_buf.deinit(testing.allocator);
    var s0 = [_]f64{3.5};
    const scalar = try View.fromSlice(&s0, &.{});
    var d0 = [_]f64{ 0, 0 };
    const sources = [_]View{
        src.view(),
        try src.view().permute(&.{ 1, 0, 2 }),
        try src.view().permute(&.{ 2, 1, 0 }),
        try src.view().slice(2, 0, 7, 2),
        try src.view().slice(1, 1, 9, 1),
        try row.view().broadcastTo(&.{ 6, 10, 7 }),
    };

    {
        for (sources) |sv| {
            const sh = sv.dims();
            var contig = try Tensor.zeros(testing.allocator, sh);
            defer contig.deinit(testing.allocator);
            const dst_contig = contig.view();
            const dst_strided = try (try (try dst_buf.view().slice(0, 0, sh[0], 1)).slice(1, 0, sh[1], 1)).slice(2, 0, 2 * sh[2], 2);
            const ref_strided = try (try (try ref_buf.view().slice(0, 0, sh[0], 1)).slice(1, 0, sh[1], 1)).slice(2, 0, 2 * sh[2], 2);
            try sv.copyTo(dst_contig);
            try sv.copyTo(dst_strided);
            try sv.copyToReference(ref_strided);

            var it = StridedIter(3).init(.{ sv, dst_contig, dst_strided });
            while (it.next()) |o| {
                try testing.expectEqual(sv.data[o[0]], dst_contig.data[o[1]]);
                try testing.expectEqual(sv.data[o[0]], dst_strided.data[o[2]]);
            }
            try testing.expectEqualSlices(f64, ref_buf.data, dst_buf.data);
        }
        try scalar.copyTo(try View.fromSlice(d0[0..1], &.{}));
        try testing.expectEqual(3.5, d0[0]);
    }
}

test "tensor alignment is 64 bytes" {
    var t = try Tensor.zeros(testing.allocator, &.{7});
    defer t.deinit(testing.allocator);

    try testing.expectEqual(0, @intFromPtr(t.data.ptr) % 64);
}

fn allocatingOps(allocator: Allocator) !void {
    var a = try Tensor.zeros(allocator, &.{ 3, 4 });
    defer a.deinit(allocator);
    var b = try Tensor.fromSlice(allocator, &.{2}, &.{ 1, 2 });
    defer b.deinit(allocator);
    var c = try (try a.view().transpose()).clone(allocator);
    defer c.deinit(allocator);
    var d = try Tensor.full(allocator, &.{ 2, 2 }, 1);
    defer d.deinit(allocator);
}

test "allocation failure at every point leaks nothing" {
    try testing.checkAllAllocationFailures(testing.allocator, allocatingOps, .{});
}

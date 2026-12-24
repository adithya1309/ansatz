const tensor = @import("tensor.zig");

pub const max_rank = tensor.max_rank;
pub const Tensor = tensor.Tensor;
pub const View = tensor.View;
pub const StridedIter = tensor.StridedIter;
pub const broadcastShape = tensor.broadcastShape;
pub const ops = @import("ops.zig");
pub const linalg = @import("linalg.zig");

test {
    _ = tensor;
    _ = ops;
    _ = linalg;
}

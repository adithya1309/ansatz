const tensor = @import("tensor.zig");

pub const max_rank = tensor.max_rank;
pub const Tensor = tensor.Tensor;
pub const View = tensor.View;
pub const StridedIter = tensor.StridedIter;

test {
    _ = tensor;
}

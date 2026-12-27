const tensor = @import("tensor.zig");

pub const max_rank = tensor.max_rank;
pub const Tensor = tensor.Tensor;
pub const View = tensor.View;
pub const StridedIter = tensor.StridedIter;
pub const broadcastShape = tensor.broadcastShape;
pub const ops = @import("ops.zig");
pub const linalg = @import("linalg.zig");
pub const dual = @import("dual.zig");
pub const Dual = dual.Dual;
pub const mechanics = @import("mechanics.zig");
pub const gemm = @import("gemm.zig");
pub const eig = @import("eig.zig");
pub const pool = @import("pool.zig");
pub const Pool = pool.Pool;

test {
    _ = tensor;
    _ = ops;
    _ = linalg;
    _ = dual;
    _ = mechanics;
    _ = gemm;
    _ = eig;
    _ = pool;
}

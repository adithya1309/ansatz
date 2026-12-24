# tensr

A CPU tensor engine written in Zig from first principles: strided tensor views, reference and SIMD/blocked/threaded kernels, numerical linear algebra, and forward-mode AD. Automatic Lagrangian dynamics serves as the validation demo. See [docs/spec.md](docs/spec.md) for scope and milestones.

Status: Milestone 1 (tensor core).

## Toolchain

Zig **0.17.1** is pinned (`build.zig.zon` `.minimum_zig_version`).

- Windows x86_64 zip: `https://ziglang.org/download/0.17.1/zig-x86_64-windows-0.17.1.zip`
- SHA256: `b03f477a1943673e02aca0f570e8030dffd536ce1f45cbc4d3326ec31159562e`

## Build and test

```powershell
zig build test
zig build test -Doptimize=ReleaseSafe
zig fmt --check .
```

## Contracts

- `Tensor` owns a 64-byte-aligned contiguous buffer. Free it with `deinit(allocator)` using the same allocator.
- `View` never owns memory. It is valid only while its backing storage (a `Tensor` or a caller slice passed to `View.fromSlice`) is alive.
- View operations (`slice`, `select`, `permute`, `transpose`, `reshape`, `broadcastTo`) change metadata only and never allocate. `reshape` needs a contiguous view; otherwise call `clone` first.
- Allocators are passed in, never stored.
- Invalid shapes, axes or ranges return errors: `RankTooLarge`, `Overflow`, `ShapeMismatch`, `InvalidAxis`, `InvalidSlice`, `NotContiguous`, `OutOfMemory`.
- Programmer errors are assertions, checked in Debug and ReleaseSafe: an out-of-bounds element or `select` index, writing to a broadcast view, or a `copyTo` destination whose address range overlaps the source (an exact same-layout alias is allowed and does nothing).

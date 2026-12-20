# rendr

Runtime-agnostic, dtype-agnostic retained layer-tree compositor and 2D vector renderer in pure Rust.

## Features

- **Zero external dependencies by default**: pure Rust CPU compositor, retained scene graph, damage tracker, and tile grid.
- **Incremental tile-based compositing**: redraws only dirty tiles when layers move, scroll, or change content. Returns `0` dirty tiles (`0 fps`) on idle frames.
- **2D vector & effect primitives**: anti-aliased SDF rounded rectangles, borders, soft drop shadows, multi-stop linear and radial gradients, and separable backdrop box blur.
- **Media & image planes**: bilinear RGBA image blitting and zero-copy planar YUV 4:2:0 video compositing (BT.709 and BT.601).
- **Dtype-agnostic surfaces**: supports `U8Srgb` and `F32Linear` surface buffers with overflow-safe allocation.
- **Optional `wgpu` backend**: enable the `wgpu` feature for WGSL shader and render pipeline support reporting `LayerRoute::Device`.

## Usage

```rust
use rendr::{
    ColorRgba, CpuCompositor, Layer, LayerContent, LayerId, LayerTree, RectF, SurfaceBuffer,
};

let mut tree = LayerTree::new();
let root = Layer::new(
    LayerId(1),
    RectF::new(0.0, 0.0, 512.0, 512.0),
    LayerContent::SolidColor(ColorRgba::from_srgb_u8([24, 28, 36, 255])),
);
tree.insert(root).unwrap();

let mut surface = SurfaceBuffer::new_u8_srgb(512, 512).unwrap();
let mut compositor = CpuCompositor::default();
let first = compositor.composite(&mut tree, &mut surface).unwrap();
assert!(first.dirty_tiles > 0);

// No mutations -> idle frame redraws zero tiles.
let idle = compositor.composite(&mut tree, &mut surface).unwrap();
assert_eq!(idle.dirty_tiles, 0);
```

## Validation

```sh
cargo clippy --no-default-features --all-targets -- -D warnings
cargo clippy --all-features --all-targets -- -D warnings
cargo test --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
```

## License

Apache-2.0

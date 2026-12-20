//! Runtime-agnostic, dtype-agnostic retained layer-tree compositor and 2D vector renderer.
//!
//! `rendr` provides a zero-dependency CPU software compositor with incremental tile-based damage
//! tracking, anti-aliased signed-distance-field rounded rectangles, linear and radial gradients,
//! backdrop box blur, bilinear RGBA image blitting, and zero-copy planar YUV 4:2:0 video
//! compositing. Enable the `wgpu` feature for the optional GPU shader and pipeline backend.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod cpu;
mod damage;
mod dtype;
mod error;
mod geometry;
#[cfg(feature = "wgpu")]
mod gpu;
mod layer;
mod tiles;

pub use cpu::{CompositeStats, CpuCompositor, SurfaceBuffer};
pub use damage::DamageTracker;
pub use dtype::{ColorRgba, LayerRoute, SurfaceDType, linear_to_srgb, srgb_to_linear};
pub use error::RendrError;
pub use geometry::{ClipShape, RectF, RoundedRectF, Transform2D};
#[cfg(feature = "wgpu")]
pub use gpu::{RENDR_LAYER_WGSL, WgpuCompositor, WgpuCompositorConfig};
pub use layer::{
    BackdropFilter, BlendMode, BoxShadow, GradientStop, Layer, LayerContent, LayerId, LayerTree,
    ResolvedLayer,
};
pub use tiles::{DEFAULT_TILE_SIZE, TileCoord, TileGrid};

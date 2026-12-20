//! Deterministic CPU software compositor and dtype-agnostic surface buffer.

mod compositor;
mod raster;
mod surface;

pub use compositor::{CompositeStats, CpuCompositor};
pub use surface::SurfaceBuffer;

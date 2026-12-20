//! Error types returned by `rendr` operations.

use std::fmt;

use crate::dtype::SurfaceDType;
use crate::layer::LayerId;

/// Errors produced by layer-tree manipulation, surface allocation, or compositing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RendrError {
    /// Surface or media dimensions must be non-zero.
    InvalidDimensions {
        /// Requested width in pixels.
        width: u32,
        /// Requested height in pixels.
        height: u32,
    },
    /// Pixel buffer byte count overflowed `usize`.
    AllocationOverflow {
        /// Requested width in pixels.
        width: u32,
        /// Requested height in pixels.
        height: u32,
        /// Number of channels per pixel.
        channels: usize,
    },
    /// Tile size must be non-zero.
    InvalidTileSize {
        /// Requested tile edge length in pixels.
        tile_size: u32,
    },
    /// Supplied pixel buffer length does not match dimensions and format.
    InvalidBufferLength {
        /// Required buffer length in elements.
        expected: usize,
        /// Provided buffer length in elements.
        actual: usize,
    },
    /// Target layer identifier does not exist in the layer tree.
    LayerNotFound(LayerId),
    /// Layer content failed structural validation.
    InvalidLayerContent {
        /// Short explanation of why the content is invalid.
        reason: &'static str,
    },
    /// Geometry contains NaN or infinite floating-point values.
    NonFiniteGeometry,
    /// Surface dtype does not match the requested view or operation.
    InvalidDType {
        /// Required surface dtype.
        expected: SurfaceDType,
        /// Actual surface dtype.
        actual: SurfaceDType,
    },
    /// Optional GPU backend reported an error.
    Gpu(String),
}

impl fmt::Display for RendrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid dimensions: {width}x{height} (must be non-zero)")
            }
            Self::AllocationOverflow {
                width,
                height,
                channels,
            } => write!(
                f,
                "allocation overflow for {width}x{height} with {channels} channels"
            ),
            Self::InvalidTileSize { tile_size } => {
                write!(f, "invalid tile size: {tile_size} (must be non-zero)")
            }
            Self::InvalidBufferLength { expected, actual } => {
                write!(
                    f,
                    "invalid buffer length: expected {expected}, got {actual}"
                )
            }
            Self::LayerNotFound(id) => write!(f, "layer not found: {}", id.0),
            Self::InvalidLayerContent { reason } => {
                write!(f, "invalid layer content: {reason}")
            }
            Self::NonFiniteGeometry => write!(f, "geometry contains NaN or infinite value"),
            Self::InvalidDType { expected, actual } => {
                write!(
                    f,
                    "invalid surface dtype: expected {expected:?}, got {actual:?}"
                )
            }
            Self::Gpu(msg) => write!(f, "gpu compositor error: {msg}"),
        }
    }
}

impl std::error::Error for RendrError {}

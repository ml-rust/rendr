//! Dtype-agnostic pixel surface buffer with overflow-safe allocation.

use crate::dtype::{ColorRgba, SurfaceDType};
use crate::error::RendrError;

/// Compositor target pixel buffer supporting 8-bit sRGB and 32-bit linear float storage.
#[derive(Debug, Clone, PartialEq)]
pub enum SurfaceBuffer {
    /// 8-bit sRGB RGBA pixel buffer (`width * height * 4` bytes, linear alpha).
    U8Srgb {
        /// Surface width in pixels.
        width: u32,
        /// Surface height in pixels.
        height: u32,
        /// Interleaved RGBA bytes.
        data: Vec<u8>,
    },
    /// 32-bit linear floating-point RGBA pixel buffer (`width * height * 4` floats).
    F32Linear {
        /// Surface width in pixels.
        width: u32,
        /// Surface height in pixels.
        height: u32,
        /// Interleaved linear RGBA floats.
        data: Vec<f32>,
    },
}

fn checked_sample_count(width: u32, height: u32, dtype: SurfaceDType) -> Result<usize, RendrError> {
    if width == 0 || height == 0 {
        return Err(RendrError::InvalidDimensions { width, height });
    }
    let overflow = RendrError::AllocationOverflow {
        width,
        height,
        channels: dtype.channels(),
    };
    let sample_count = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(dtype.channels()))
        .ok_or_else(|| overflow.clone())?;
    let byte_len = sample_count
        .checked_mul(dtype.bytes_per_channel())
        .ok_or_else(|| overflow.clone())?;
    if byte_len > isize::MAX as usize {
        return Err(overflow);
    }
    Ok(sample_count)
}

impl SurfaceBuffer {
    /// Allocates a zero-initialized surface buffer for the requested `dtype`.
    ///
    /// [`SurfaceDType::F16Linear`] currently returns [`RendrError::InvalidDType`] on the CPU
    /// backend because software compositing stores `U8Srgb` or `F32Linear` natively.
    pub fn new(width: u32, height: u32, dtype: SurfaceDType) -> Result<Self, RendrError> {
        match dtype {
            SurfaceDType::U8Srgb => Self::new_u8_srgb(width, height),
            SurfaceDType::F32Linear => Self::new_f32_linear(width, height),
            SurfaceDType::F16Linear => Err(RendrError::InvalidDType {
                expected: SurfaceDType::F32Linear,
                actual: SurfaceDType::F16Linear,
            }),
        }
    }

    /// Allocates a zero-initialized [`SurfaceDType::U8Srgb`] surface buffer.
    pub fn new_u8_srgb(width: u32, height: u32) -> Result<Self, RendrError> {
        let len = checked_sample_count(width, height, SurfaceDType::U8Srgb)?;
        Ok(Self::U8Srgb {
            width,
            height,
            data: vec![0u8; len],
        })
    }

    /// Allocates a zero-initialized [`SurfaceDType::F32Linear`] surface buffer.
    pub fn new_f32_linear(width: u32, height: u32) -> Result<Self, RendrError> {
        let len = checked_sample_count(width, height, SurfaceDType::F32Linear)?;
        Ok(Self::F32Linear {
            width,
            height,
            data: vec![0.0f32; len],
        })
    }

    /// Surface width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        match self {
            Self::U8Srgb { width, .. } | Self::F32Linear { width, .. } => *width,
        }
    }

    /// Surface height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        match self {
            Self::U8Srgb { height, .. } | Self::F32Linear { height, .. } => *height,
        }
    }

    /// Storage dtype of this surface buffer.
    #[must_use]
    pub const fn dtype(&self) -> SurfaceDType {
        match self {
            Self::U8Srgb { .. } => SurfaceDType::U8Srgb,
            Self::F32Linear { .. } => SurfaceDType::F32Linear,
        }
    }

    /// Reads a pixel at `(x, y)` converted to linear [`ColorRgba`].
    #[must_use]
    pub fn get_pixel_linear(&self, x: u32, y: u32) -> ColorRgba {
        let width = self.width();
        let height = self.height();
        if x >= width || y >= height {
            return ColorRgba::TRANSPARENT;
        }
        let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
        match self {
            Self::U8Srgb { data, .. } => {
                if let Some(px) = data.get(idx..idx + 4) {
                    ColorRgba::from_srgb_u8([px[0], px[1], px[2], px[3]])
                } else {
                    ColorRgba::TRANSPARENT
                }
            }
            Self::F32Linear { data, .. } => {
                if let Some(px) = data.get(idx..idx + 4) {
                    ColorRgba::new(px[0], px[1], px[2], px[3])
                } else {
                    ColorRgba::TRANSPARENT
                }
            }
        }
    }

    /// Writes a linear [`ColorRgba`] pixel to `(x, y)`.
    pub fn set_pixel_linear(&mut self, x: u32, y: u32, color: ColorRgba) {
        let width = self.width();
        let height = self.height();
        if x >= width || y >= height {
            return;
        }
        let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
        match self {
            Self::U8Srgb { data, .. } => {
                if let Some(dst) = data.get_mut(idx..idx + 4) {
                    let srgb = color.to_srgb_u8();
                    dst.copy_from_slice(&srgb);
                }
            }
            Self::F32Linear { data, .. } => {
                if let Some(dst) = data.get_mut(idx..idx + 4) {
                    dst[0] = color.r;
                    dst[1] = color.g;
                    dst[2] = color.b;
                    dst[3] = color.a;
                }
            }
        }
    }

    /// Fills the half-open pixel region `[x0, y0, x1, y1)` with `color`.
    pub fn clear_region(&mut self, bounds: (u32, u32, u32, u32), color: ColorRgba) {
        let (x0, y0, x1, y1) = bounds;
        let width = self.width();
        let height = self.height();
        let cx0 = x0.min(width);
        let cy0 = y0.min(height);
        let cx1 = x1.min(width);
        let cy1 = y1.min(height);
        match self {
            Self::U8Srgb { data, .. } => {
                let srgb = color.to_srgb_u8();
                for y in cy0..cy1 {
                    let row = (y as usize) * (width as usize);
                    for x in cx0..cx1 {
                        let idx = (row + x as usize) * 4;
                        if let Some(dst) = data.get_mut(idx..idx + 4) {
                            dst.copy_from_slice(&srgb);
                        }
                    }
                }
            }
            Self::F32Linear { data, .. } => {
                let arr = color.to_array();
                for y in cy0..cy1 {
                    let row = (y as usize) * (width as usize);
                    for x in cx0..cx1 {
                        let idx = (row + x as usize) * 4;
                        if let Some(dst) = data.get_mut(idx..idx + 4) {
                            dst.copy_from_slice(&arr);
                        }
                    }
                }
            }
        }
    }

    /// Returns the raw `U8Srgb` slice if this surface uses [`SurfaceDType::U8Srgb`].
    #[must_use]
    pub fn as_u8_srgb(&self) -> Option<&[u8]> {
        match self {
            Self::U8Srgb { data, .. } => Some(data),
            Self::F32Linear { .. } => None,
        }
    }

    /// Returns the raw `F32Linear` slice if this surface uses [`SurfaceDType::F32Linear`].
    #[must_use]
    pub fn as_f32_linear(&self) -> Option<&[f32]> {
        match self {
            Self::F32Linear { data, .. } => Some(data),
            Self::U8Srgb { .. } => None,
        }
    }

    /// Exports the surface as an 8-bit sRGB RGBA byte vector.
    #[must_use]
    pub fn to_srgb_u8_vec(&self) -> Vec<u8> {
        match self {
            Self::U8Srgb { data, .. } => data.clone(),
            Self::F32Linear { data, .. } => {
                let mut out = Vec::with_capacity(data.len());
                for chunk in data.as_chunks::<4>().0 {
                    let c = ColorRgba::new(chunk[0], chunk[1], chunk[2], chunk[3]);
                    out.extend_from_slice(&c.to_srgb_u8());
                }
                out
            }
        }
    }
}

//! Surface data types, execution routing labels, and linear RGBA color math.

use crate::layer::BlendMode;

/// Pixel storage format of a compositor surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurfaceDType {
    /// 8-bit unsigned integer RGBA in sRGB transfer space (alpha is linear).
    U8Srgb,
    /// 16-bit IEEE-754 floating-point RGBA in linear light space.
    F16Linear,
    /// 32-bit IEEE-754 floating-point RGBA in linear light space.
    F32Linear,
}

impl SurfaceDType {
    /// Number of color channels per pixel (always 4: R, G, B, A).
    #[must_use]
    pub const fn channels(self) -> usize {
        4
    }

    /// Bytes occupied by a single scalar channel.
    #[must_use]
    pub const fn bytes_per_channel(self) -> usize {
        match self {
            Self::U8Srgb => 1,
            Self::F16Linear => 2,
            Self::F32Linear => 4,
        }
    }

    /// Returns `true` when RGB channels are stored in linear light space.
    #[must_use]
    pub const fn is_linear(self) -> bool {
        match self {
            Self::U8Srgb => false,
            Self::F16Linear | Self::F32Linear => true,
        }
    }
}

/// Execution route reported for a compositor pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerRoute {
    /// Composited directly on a GPU device.
    Device,
    /// Rasterized on host and uploaded to a GPU device.
    HostUpload,
    /// Composited purely on the CPU host with no GPU involvement.
    HostOnly,
}

/// Straight-alpha RGBA color in linear light space.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ColorRgba {
    /// Linear red channel in `[0.0, 1.0]` for standard gamut colors.
    pub r: f32,
    /// Linear green channel in `[0.0, 1.0]` for standard gamut colors.
    pub g: f32,
    /// Linear blue channel in `[0.0, 1.0]` for standard gamut colors.
    pub b: f32,
    /// Linear opacity in `[0.0, 1.0]`.
    pub a: f32,
}

impl ColorRgba {
    /// Fully transparent black.
    pub const TRANSPARENT: Self = Self::new(0.0, 0.0, 0.0, 0.0);
    /// Opaque black.
    pub const BLACK: Self = Self::new(0.0, 0.0, 0.0, 1.0);
    /// Opaque white.
    pub const WHITE: Self = Self::new(1.0, 1.0, 1.0, 1.0);

    /// Creates a linear RGBA color from individual channel values.
    #[must_use]
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    /// Creates a linear RGBA color from a 4-element array.
    #[must_use]
    pub const fn from_array(rgba: [f32; 4]) -> Self {
        Self {
            r: rgba[0],
            g: rgba[1],
            b: rgba[2],
            a: rgba[3],
        }
    }

    /// Converts this color to a 4-element linear array.
    #[must_use]
    pub const fn to_array(self) -> [f32; 4] {
        [self.r, self.g, self.b, self.a]
    }

    /// Converts an 8-bit sRGB RGBA pixel (linear alpha) into linear [`ColorRgba`].
    #[must_use]
    pub fn from_srgb_u8(rgba: [u8; 4]) -> Self {
        let inv = 1.0 / 255.0;
        Self {
            r: srgb_to_linear(f32::from(rgba[0]) * inv),
            g: srgb_to_linear(f32::from(rgba[1]) * inv),
            b: srgb_to_linear(f32::from(rgba[2]) * inv),
            a: f32::from(rgba[3]) * inv,
        }
    }

    /// Converts this linear color into an 8-bit sRGB RGBA pixel (linear alpha).
    #[must_use]
    pub fn to_srgb_u8(self) -> [u8; 4] {
        let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        [
            to_u8(linear_to_srgb(self.r)),
            to_u8(linear_to_srgb(self.g)),
            to_u8(linear_to_srgb(self.b)),
            to_u8(self.a),
        ]
    }

    /// Returns a copy with channels clamped to `[0.0, 1.0]`.
    #[must_use]
    pub fn clamp01(self) -> Self {
        Self {
            r: self.r.clamp(0.0, 1.0),
            g: self.g.clamp(0.0, 1.0),
            b: self.b.clamp(0.0, 1.0),
            a: self.a.clamp(0.0, 1.0),
        }
    }

    /// Returns a copy with alpha replaced by `alpha`.
    #[must_use]
    pub const fn with_alpha(self, alpha: f32) -> Self {
        Self { a: alpha, ..self }
    }

    /// Returns a copy with alpha multiplied by `factor`.
    #[must_use]
    pub fn scale_alpha(self, factor: f32) -> Self {
        Self {
            a: (self.a * factor).clamp(0.0, 1.0),
            ..self
        }
    }

    /// Linearly interpolates between `self` and `other` by `t`.
    #[must_use]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let u = t.clamp(0.0, 1.0);
        let inv = 1.0 - u;
        Self {
            r: self.r * inv + other.r * u,
            g: self.g * inv + other.g * u,
            b: self.b * inv + other.b * u,
            a: self.a * inv + other.a * u,
        }
    }

    /// Composites straight-alpha `src` over `dst` using Porter-Duff source-over and `mode`.
    #[must_use]
    pub fn blend_over(src: Self, dst: Self, mode: BlendMode) -> Self {
        let sa = src.a.clamp(0.0, 1.0);
        if sa <= 0.0 {
            return dst;
        }
        let da = dst.a.clamp(0.0, 1.0);
        let out_a = sa + da * (1.0 - sa);
        if out_a <= 0.0 {
            return Self::TRANSPARENT;
        }
        let blend_channel = |sc: f32, dc: f32| match mode {
            BlendMode::Normal => sc,
            BlendMode::Multiply => sc * dc,
            BlendMode::Screen => sc + dc - sc * dc,
        };
        let br = blend_channel(src.r, dst.r);
        let bg = blend_channel(src.g, dst.g);
        let bb = blend_channel(src.b, dst.b);

        let inv_sa = 1.0 - sa;
        let inv_da = 1.0 - da;
        let sr = (inv_da * src.r + da * br) * sa + inv_sa * da * dst.r;
        let sg = (inv_da * src.g + da * bg) * sa + inv_sa * da * dst.g;
        let sb = (inv_da * src.b + da * bb) * sa + inv_sa * da * dst.b;
        let inv_a = 1.0 / out_a;
        Self {
            r: (sr * inv_a).clamp(0.0, 1.0),
            g: (sg * inv_a).clamp(0.0, 1.0),
            b: (sb * inv_a).clamp(0.0, 1.0),
            a: out_a.clamp(0.0, 1.0),
        }
    }
}

/// Converts a normalized sRGB channel value in `[0.0, 1.0]` to linear light.
#[must_use]
pub fn srgb_to_linear(value: f32) -> f32 {
    let c = value.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a normalized linear light channel value in `[0.0, 1.0]` to sRGB.
#[must_use]
pub fn linear_to_srgb(value: f32) -> f32 {
    let c = value.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

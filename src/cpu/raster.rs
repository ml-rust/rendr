//! Per-pixel sampling and filter helpers for the CPU software compositor.

use crate::dtype::{ColorRgba, srgb_to_linear};
use crate::geometry::{RectF, RoundedRectF};
use crate::layer::{BoxShadow, GradientStop};

use super::surface::SurfaceBuffer;

/// Evaluates a multi-stop gradient at normalized parameter `t`.
pub(super) fn sample_gradient_stops(stops: &[GradientStop], t: f32) -> ColorRgba {
    let Some(first) = stops.first() else {
        return ColorRgba::TRANSPARENT;
    };
    if t <= first.offset || stops.len() == 1 {
        return first.color;
    }
    for pair in stops.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if t <= b.offset {
            let span = b.offset - a.offset;
            if span <= f32::EPSILON {
                return b.color;
            }
            return a.color.lerp(b.color, (t - a.offset) / span);
        }
    }
    stops.last().map_or(ColorRgba::TRANSPARENT, |s| s.color)
}

/// Evaluates a linear gradient in local layer coordinates.
pub(super) fn sample_linear_gradient(
    start: [f32; 2],
    end: [f32; 2],
    stops: &[GradientStop],
    lx: f32,
    ly: f32,
) -> ColorRgba {
    let dx = end[0] - start[0];
    let dy = end[1] - start[1];
    let len_sq = dx * dx + dy * dy;
    let t = if len_sq <= f32::EPSILON {
        0.0
    } else {
        ((lx - start[0]) * dx + (ly - start[1]) * dy) / len_sq
    };
    sample_gradient_stops(stops, t.clamp(0.0, 1.0))
}

/// Evaluates a radial gradient in local layer coordinates.
pub(super) fn sample_radial_gradient(
    center: [f32; 2],
    radius: f32,
    stops: &[GradientStop],
    lx: f32,
    ly: f32,
) -> ColorRgba {
    let dx = lx - center[0];
    let dy = ly - center[1];
    let dist = (dx * dx + dy * dy).sqrt();
    let t = if radius <= f32::EPSILON {
        1.0
    } else {
        (dist / radius).clamp(0.0, 1.0)
    };
    sample_gradient_stops(stops, t)
}

/// Style parameters for an anti-aliased rounded box.
pub(super) struct RoundedBoxStyle {
    pub(super) fill: ColorRgba,
    pub(super) border_width: f32,
    pub(super) border_color: ColorRgba,
    pub(super) shadow: Option<BoxShadow>,
}

/// Samples a rounded box with optional crisp border and soft drop shadow at `(lx, ly)`.
pub(super) fn sample_rounded_box(
    bounds: RectF,
    corner_radius: f32,
    style: RoundedBoxStyle,
    lx: f32,
    ly: f32,
) -> ColorRgba {
    let outer = RoundedRectF::new(bounds, corner_radius);
    let sd = outer.signed_distance(lx, ly);
    let outer_cov = (0.5 - sd).clamp(0.0, 1.0);

    let mut result = ColorRgba::TRANSPARENT;
    if let Some(sh) = style.shadow {
        let shadow_alpha = sample_shadow_alpha(bounds, corner_radius, sh, lx, ly);
        if shadow_alpha > 0.0 {
            result = sh.color.scale_alpha(shadow_alpha);
        }
    }

    if outer_cov <= 0.0 {
        return result;
    }

    let box_color = if style.border_width > 0.0 && style.border_color.a > 0.0 {
        let inner_t = (0.5 - (sd + style.border_width)).clamp(0.0, 1.0);
        style.border_color.lerp(style.fill, inner_t)
    } else {
        style.fill
    };
    let fg = box_color.scale_alpha(outer_cov);
    ColorRgba::blend_over(fg, result, crate::layer::BlendMode::Normal)
}

fn sample_shadow_alpha(
    bounds: RectF,
    corner_radius: f32,
    shadow: BoxShadow,
    lx: f32,
    ly: f32,
) -> f32 {
    let sh_rect = bounds
        .translate(shadow.offset_x, shadow.offset_y)
        .expand(shadow.spread);
    let sh_radius = (corner_radius + shadow.spread).max(0.0);
    let sd = RoundedRectF::new(sh_rect, sh_radius).signed_distance(lx, ly);
    let blur = shadow.blur_radius.max(0.0);
    if blur <= 0.5 {
        return (0.5 - sd).clamp(0.0, 1.0);
    }
    // Smooth analytical shadow falloff matching multi-pass Gaussian blur visually.
    let t = (0.5 - sd / (blur * 1.5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Bilinearly samples an 8-bit sRGB RGBA image in normalized UV coordinates `[0, 1]`.
pub(super) fn sample_image_rgba_bilinear(
    width: u32,
    height: u32,
    pixels: &[u8],
    u: f32,
    v: f32,
) -> ColorRgba {
    if width == 0 || height == 0 {
        return ColorRgba::TRANSPARENT;
    }
    let fx = (u.clamp(0.0, 1.0) * width as f32 - 0.5).clamp(0.0, (width - 1) as f32);
    let fy = (v.clamp(0.0, 1.0) * height as f32 - 0.5).clamp(0.0, (height - 1) as f32);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let p00 = fetch_rgba(width, pixels, x0, y0);
    let p10 = fetch_rgba(width, pixels, x1, y0);
    let p01 = fetch_rgba(width, pixels, x0, y1);
    let p11 = fetch_rgba(width, pixels, x1, y1);
    let top = p00.lerp(p10, tx);
    let bot = p01.lerp(p11, tx);
    top.lerp(bot, ty)
}

fn fetch_rgba(width: u32, pixels: &[u8], x: u32, y: u32) -> ColorRgba {
    let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
    if let Some(px) = pixels.get(idx..idx + 4) {
        ColorRgba::from_srgb_u8([px[0], px[1], px[2], px[3]])
    } else {
        ColorRgba::TRANSPARENT
    }
}

/// Borrowed planar YUV 4:2:0 frame descriptor for bilinear sampling.
pub(super) struct Yuv420Frame<'a> {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) y: &'a [u8],
    pub(super) u: &'a [u8],
    pub(super) v: &'a [u8],
    pub(super) bt601: bool,
}

/// Samples a planar YUV 4:2:0 frame in normalized UV coordinates `[0, 1]`.
pub(super) fn sample_yuv420_bilinear(frame: &Yuv420Frame<'_>, u: f32, v: f32) -> ColorRgba {
    if frame.width == 0 || frame.height == 0 {
        return ColorRgba::TRANSPARENT;
    }
    let y_sample = sample_plane_bilinear(frame.width, frame.height, frame.y, u, v);
    let cw = frame.width.div_ceil(2);
    let ch = frame.height.div_ceil(2);
    let cb = sample_plane_bilinear(cw, ch, frame.u, u, v) - 0.5;
    let cr = sample_plane_bilinear(cw, ch, frame.v, u, v) - 0.5;

    let (r_srgb, g_srgb, b_srgb) = if frame.bt601 {
        (
            y_sample + 1.402 * cr,
            y_sample - 0.344_136 * cb - 0.714_136 * cr,
            y_sample + 1.772 * cb,
        )
    } else {
        // BT.709 matrix (full-range Y in [0, 1], Cb/Cr centered at 0.0).
        (
            y_sample + 1.5748 * cr,
            y_sample - 0.187_324 * cb - 0.468_124 * cr,
            y_sample + 1.8556 * cb,
        )
    };
    ColorRgba::new(
        srgb_to_linear(r_srgb),
        srgb_to_linear(g_srgb),
        srgb_to_linear(b_srgb),
        1.0,
    )
}

fn sample_plane_bilinear(width: u32, height: u32, plane: &[u8], u: f32, v: f32) -> f32 {
    let fx = (u.clamp(0.0, 1.0) * width as f32 - 0.5).clamp(0.0, (width - 1) as f32);
    let fy = (v.clamp(0.0, 1.0) * height as f32 - 0.5).clamp(0.0, (height - 1) as f32);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let inv = 1.0 / 255.0;
    let read = |x: u32, y: u32| -> f32 {
        let idx = (y as usize) * (width as usize) + (x as usize);
        plane.get(idx).map_or(0.0, |b| f32::from(*b) * inv)
    };
    let top = read(x0, y0) * (1.0 - tx) + read(x1, y0) * tx;
    let bot = read(x0, y1) * (1.0 - tx) + read(x1, y1) * tx;
    top * (1.0 - ty) + bot * ty
}

const MAX_BLUR_RADIUS: i32 = 128;

/// Applies a separable 2-pass box blur to `surface` within pixel bounds `(x0, y0, x1, y1)`.
pub(super) fn apply_backdrop_blur(
    surface: &mut SurfaceBuffer,
    bounds: (u32, u32, u32, u32),
    radius_px: f32,
) {
    if !radius_px.is_finite() || radius_px <= 0.0 {
        return;
    }
    let radius = radius_px.round().min(MAX_BLUR_RADIUS as f32) as i32;
    if radius <= 0 {
        return;
    }
    let (x0, y0, x1, y1) = bounds;
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let w = (x1 - x0) as usize;
    let h = (y1 - y0) as usize;
    let mut src = Vec::with_capacity(w * h);
    for y in y0..y1 {
        for x in x0..x1 {
            src.push(surface.get_pixel_linear(x, y));
        }
    }
    let mut temp = vec![ColorRgba::TRANSPARENT; w * h];
    let max_x = w as i32 - 1;
    let max_y = h as i32 - 1;
    let span = (2 * radius + 1) as f32;

    // Horizontal pass.
    for row in 0..h {
        let row_off = row * w;
        for col in 0..w {
            let mut acc = ColorRgba::TRANSPARENT;
            for k in -radius..=radius {
                let sc = (col as i32 + k).clamp(0, max_x) as usize;
                let p = src[row_off + sc];
                acc.r += p.r;
                acc.g += p.g;
                acc.b += p.b;
                acc.a += p.a;
            }
            temp[row_off + col] =
                ColorRgba::new(acc.r / span, acc.g / span, acc.b / span, acc.a / span);
        }
    }

    // Vertical pass directly back into the surface.
    for row in 0..h {
        for col in 0..w {
            let mut acc = ColorRgba::TRANSPARENT;
            for k in -radius..=radius {
                let sr = (row as i32 + k).clamp(0, max_y) as usize;
                let p = temp[sr * w + col];
                acc.r += p.r;
                acc.g += p.g;
                acc.b += p.b;
                acc.a += p.a;
            }
            let out = ColorRgba::new(acc.r / span, acc.g / span, acc.b / span, acc.a / span);
            surface.set_pixel_linear(x0 + col as u32, y0 + row as u32, out);
        }
    }
}

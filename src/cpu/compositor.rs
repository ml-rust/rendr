//! Incremental tile-based CPU compositor driving a [`LayerTree`] onto a [`SurfaceBuffer`].

use crate::dtype::{ColorRgba, LayerRoute};
use crate::error::RendrError;
use crate::geometry::RoundedRectF;
use crate::layer::{BackdropFilter, LayerContent, LayerTree, ResolvedLayer};
use crate::tiles::{DEFAULT_TILE_SIZE, TileGrid};

use super::raster::{
    RoundedBoxStyle, Yuv420Frame, apply_backdrop_blur, sample_image_rgba_bilinear,
    sample_linear_gradient, sample_radial_gradient, sample_rounded_box, sample_yuv420_bilinear,
};
use super::surface::SurfaceBuffer;

/// Telemetry returned after a single compositor pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompositeStats {
    /// Number of tiles that were redrawn during this frame (`0` on idle frames).
    pub dirty_tiles: usize,
    /// Total number of tiles covering the target surface.
    pub total_tiles: usize,
    /// Total number of layer-tile draw invocations performed.
    pub layers_drawn: usize,
    /// Execution route used for this frame.
    pub route: LayerRoute,
}

/// Deterministic, zero-dependency CPU software compositor.
#[derive(Debug, Clone)]
pub struct CpuCompositor {
    tile_size: u32,
    clear_color: ColorRgba,
}

impl Default for CpuCompositor {
    fn default() -> Self {
        Self {
            tile_size: DEFAULT_TILE_SIZE,
            clear_color: ColorRgba::TRANSPARENT,
        }
    }
}

impl CpuCompositor {
    /// Creates a CPU compositor using square tiles of `tile_size` pixels.
    pub fn new(tile_size: u32) -> Result<Self, RendrError> {
        if tile_size == 0 {
            return Err(RendrError::InvalidTileSize { tile_size });
        }
        Ok(Self {
            tile_size,
            clear_color: ColorRgba::TRANSPARENT,
        })
    }

    /// Sets the clear color used to initialize dirty tiles before compositing layers.
    #[must_use]
    pub const fn with_clear_color(mut self, clear_color: ColorRgba) -> Self {
        self.clear_color = clear_color;
        self
    }

    /// Configured tile edge length in pixels.
    #[must_use]
    pub const fn tile_size(&self) -> u32 {
        self.tile_size
    }

    /// Composites only dirty tiles of `tree` into `surface` and clears pending damage.
    ///
    /// Returns `dirty_tiles == 0` and `layers_drawn == 0` when the tree is idle.
    pub fn composite(
        &mut self,
        tree: &mut LayerTree,
        surface: &mut SurfaceBuffer,
    ) -> Result<CompositeStats, RendrError> {
        let grid = TileGrid::new(surface.width(), surface.height(), self.tile_size)?;
        let total_tiles = grid.total_tiles();
        if tree.is_idle() {
            return Ok(CompositeStats {
                dirty_tiles: 0,
                total_tiles,
                layers_drawn: 0,
                route: LayerRoute::HostOnly,
            });
        }

        let dirty_rects = tree.take_damage();
        let dirty_tiles = grid.dirty_tiles(&dirty_rects);
        if dirty_tiles.is_empty() {
            return Ok(CompositeStats {
                dirty_tiles: 0,
                total_tiles,
                layers_drawn: 0,
                route: LayerRoute::HostOnly,
            });
        }

        let resolved = tree.ordered_layers();
        let mut layers_drawn = 0usize;
        for coord in &dirty_tiles {
            let tile_bounds = grid.tile_pixel_bounds(*coord);
            let tile_rect = grid.tile_rect(*coord);
            surface.clear_region(tile_bounds, self.clear_color);

            for layer in &resolved {
                if !layer.world_paint_bounds.intersects(tile_rect) {
                    continue;
                }
                composite_layer_into_tile(layer, tile_bounds, surface);
                layers_drawn += 1;
            }
        }

        Ok(CompositeStats {
            dirty_tiles: dirty_tiles.len(),
            total_tiles,
            layers_drawn,
            route: LayerRoute::HostOnly,
        })
    }
}

fn composite_layer_into_tile(
    layer: &ResolvedLayer,
    tile_bounds: (u32, u32, u32, u32),
    surface: &mut SurfaceBuffer,
) {
    let Some(inv_tf) = layer.world_transform.invert() else {
        return;
    };
    let Some(paint_px) = layer
        .world_paint_bounds
        .to_pixel_bounds(surface.width(), surface.height())
    else {
        return;
    };
    let x0 = paint_px.0.max(tile_bounds.0);
    let y0 = paint_px.1.max(tile_bounds.1);
    let x1 = paint_px.2.min(tile_bounds.2);
    let y1 = paint_px.3.min(tile_bounds.3);
    if x1 <= x0 || y1 <= y0 {
        return;
    }

    if let BackdropFilter::Blur { radius_px } = layer.backdrop_filter {
        apply_backdrop_blur(surface, (x0, y0, x1, y1), radius_px);
    }

    for py in y0..y1 {
        let wy = py as f32 + 0.5;
        for px in x0..x1 {
            let wx = px as f32 + 0.5;
            let clip_cov = clip_coverage(&layer.clips, wx, wy);
            if clip_cov <= 0.0 {
                continue;
            }
            let [lx, ly] = inv_tf.transform_point([wx, wy]);
            let src = sample_layer_content(layer, lx, ly);
            if src.a <= 0.0 {
                continue;
            }
            let modulated = src.scale_alpha(layer.opacity * clip_cov);
            if modulated.a <= 0.0 {
                continue;
            }
            let dst = surface.get_pixel_linear(px, py);
            let blended = ColorRgba::blend_over(modulated, dst, layer.blend_mode);
            surface.set_pixel_linear(px, py, blended);
        }
    }
}

fn clip_coverage(clips: &[crate::geometry::ClipShape], wx: f32, wy: f32) -> f32 {
    let mut cov = 1.0f32;
    for clip in clips {
        cov *= clip.coverage(wx, wy);
        if cov <= 0.0 {
            return 0.0;
        }
    }
    cov
}

fn sample_layer_content(layer: &ResolvedLayer, lx: f32, ly: f32) -> ColorRgba {
    let bounds = layer.bounds;
    let rr = RoundedRectF::new(bounds, layer.corner_radius);
    match &layer.content {
        LayerContent::SolidColor(color) => {
            let cov = rr.coverage(lx, ly);
            if cov <= 0.0 {
                ColorRgba::TRANSPARENT
            } else {
                color.scale_alpha(cov)
            }
        }
        LayerContent::RoundedBox {
            fill,
            border_width,
            border_color,
            shadow,
        } => sample_rounded_box(
            bounds,
            layer.corner_radius,
            RoundedBoxStyle {
                fill: *fill,
                border_width: *border_width,
                border_color: *border_color,
                shadow: *shadow,
            },
            lx,
            ly,
        ),
        LayerContent::LinearGradient { start, end, stops } => {
            let cov = rr.coverage(lx, ly);
            if cov <= 0.0 {
                return ColorRgba::TRANSPARENT;
            }
            sample_linear_gradient(*start, *end, stops, lx, ly).scale_alpha(cov)
        }
        LayerContent::RadialGradient {
            center,
            radius,
            stops,
        } => {
            let cov = rr.coverage(lx, ly);
            if cov <= 0.0 {
                return ColorRgba::TRANSPARENT;
            }
            sample_radial_gradient(*center, *radius, stops, lx, ly).scale_alpha(cov)
        }
        LayerContent::ImageRgba {
            width,
            height,
            pixels,
        } => {
            let cov = rr.coverage(lx, ly);
            if cov <= 0.0 || bounds.is_empty() {
                return ColorRgba::TRANSPARENT;
            }
            let u = (lx - bounds.x) / bounds.width;
            let v = (ly - bounds.y) / bounds.height;
            sample_image_rgba_bilinear(*width, *height, pixels, u, v).scale_alpha(cov)
        }
        LayerContent::VideoPlaneYuv {
            width,
            height,
            y,
            u,
            v,
            bt601,
        } => {
            let cov = rr.coverage(lx, ly);
            if cov <= 0.0 || bounds.is_empty() {
                return ColorRgba::TRANSPARENT;
            }
            let uu = (lx - bounds.x) / bounds.width;
            let vv = (ly - bounds.y) / bounds.height;
            let frame = Yuv420Frame {
                width: *width,
                height: *height,
                y,
                u,
                v,
                bt601: *bt601,
            };
            sample_yuv420_bilinear(&frame, uu, vv).scale_alpha(cov)
        }
    }
}

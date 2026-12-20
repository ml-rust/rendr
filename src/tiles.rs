//! Configurable tile grid mapping dirty rectangles to discrete surface tiles.

use crate::error::RendrError;
use crate::geometry::RectF;

/// Default square tile edge length in pixels.
pub const DEFAULT_TILE_SIZE: u32 = 256;

/// Zero-based tile coordinate in a [`TileGrid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TileCoord {
    /// Column index (`0..cols`).
    pub col: u32,
    /// Row index (`0..rows`).
    pub row: u32,
}

/// Partitions a surface into fixed-size square tiles for incremental compositing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileGrid {
    width: u32,
    height: u32,
    tile_size: u32,
    cols: u32,
    rows: u32,
}

impl TileGrid {
    /// Creates a tile grid covering `width x height` pixels with square tiles of `tile_size`.
    pub fn new(width: u32, height: u32, tile_size: u32) -> Result<Self, RendrError> {
        if width == 0 || height == 0 {
            return Err(RendrError::InvalidDimensions { width, height });
        }
        if tile_size == 0 {
            return Err(RendrError::InvalidTileSize { tile_size });
        }
        let cols = width.div_ceil(tile_size);
        let rows = height.div_ceil(tile_size);
        Ok(Self {
            width,
            height,
            tile_size,
            cols,
            rows,
        })
    }

    /// Surface width in pixels.
    #[must_use]
    pub const fn width(self) -> u32 {
        self.width
    }

    /// Surface height in pixels.
    #[must_use]
    pub const fn height(self) -> u32 {
        self.height
    }

    /// Tile edge length in pixels.
    #[must_use]
    pub const fn tile_size(self) -> u32 {
        self.tile_size
    }

    /// Number of tile columns.
    #[must_use]
    pub const fn cols(self) -> u32 {
        self.cols
    }

    /// Number of tile rows.
    #[must_use]
    pub const fn rows(self) -> u32 {
        self.rows
    }

    /// Total number of tiles covering the surface.
    #[must_use]
    pub const fn total_tiles(self) -> usize {
        (self.cols as usize).saturating_mul(self.rows as usize)
    }

    /// Returns pixel bounds `(x0, y0, x1, y1)` clamped to the surface dimensions.
    #[must_use]
    pub fn tile_pixel_bounds(self, coord: TileCoord) -> (u32, u32, u32, u32) {
        let x0 = coord.col.saturating_mul(self.tile_size).min(self.width);
        let y0 = coord.row.saturating_mul(self.tile_size).min(self.height);
        let x1 = x0.saturating_add(self.tile_size).min(self.width);
        let y1 = y0.saturating_add(self.tile_size).min(self.height);
        (x0, y0, x1, y1)
    }

    /// Returns the floating-point rectangle covered by `coord`.
    #[must_use]
    pub fn tile_rect(self, coord: TileCoord) -> RectF {
        let (x0, y0, x1, y1) = self.tile_pixel_bounds(coord);
        RectF::from_min_max(x0 as f32, y0 as f32, x1 as f32, y1 as f32)
    }

    /// Returns deduplicated, sorted tile coordinates intersecting any rectangle in `dirty_rects`.
    #[must_use]
    pub fn dirty_tiles(self, dirty_rects: &[RectF]) -> Vec<TileCoord> {
        if dirty_rects.is_empty() {
            return Vec::new();
        }
        let mut tiles = Vec::new();
        for rect in dirty_rects {
            let Some((x0, y0, x1, y1)) = rect.to_pixel_bounds(self.width, self.height) else {
                continue;
            };
            let min_col = x0 / self.tile_size;
            let max_col = (x1 - 1) / self.tile_size;
            let min_row = y0 / self.tile_size;
            let max_row = (y1 - 1) / self.tile_size;
            for row in min_row..=max_row {
                for col in min_col..=max_col {
                    tiles.push(TileCoord { col, row });
                }
            }
        }
        tiles.sort_unstable();
        tiles.dedup();
        tiles
    }
}

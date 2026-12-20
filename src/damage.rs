//! Dirty-region damage tracking for incremental retained-layer compositing.

use crate::geometry::RectF;

/// Tracks dirty world-space rectangles that require recompositing.
#[derive(Debug, Clone, Default)]
pub struct DamageTracker {
    rects: Vec<RectF>,
    max_rects: usize,
}

impl DamageTracker {
    /// Default upper bound on tracked rectangles before coalescing overlapping items.
    pub const DEFAULT_MAX_RECTS: usize = 32;

    /// Creates an empty damage tracker.
    #[must_use]
    pub fn new() -> Self {
        Self {
            rects: Vec::new(),
            max_rects: Self::DEFAULT_MAX_RECTS,
        }
    }

    /// Returns `true` when no regions are dirty (idle compositor state).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rects.is_empty()
    }

    /// Returns the currently tracked dirty rectangles.
    #[must_use]
    pub fn dirty_rects(&self) -> &[RectF] {
        &self.rects
    }

    /// Marks `rect` dirty, merging with any overlapping existing rectangle.
    pub fn mark_rect(&mut self, rect: RectF) {
        if rect.is_empty() {
            return;
        }
        let mut merged = rect;
        let mut i = 0;
        while i < self.rects.len() {
            if self.rects[i].intersects(merged) {
                let removed = self.rects.swap_remove(i);
                merged = merged.union(removed);
                // Re-scan from the start because the expanded rect may overlap earlier entries.
                i = 0;
            } else {
                i += 1;
            }
        }
        self.rects.push(merged);
        self.coalesce_if_needed();
    }

    /// Clears all pending dirty rectangles.
    pub fn clear(&mut self) {
        self.rects.clear();
    }

    /// Drains and returns all pending dirty rectangles.
    #[must_use]
    pub fn take(&mut self) -> Vec<RectF> {
        std::mem::take(&mut self.rects)
    }

    /// Returns the bounding union of all pending dirty rectangles, if any.
    #[must_use]
    pub fn bounding_rect(&self) -> Option<RectF> {
        let mut iter = self.rects.iter().copied();
        let first = iter.next()?;
        Some(iter.fold(first, RectF::union))
    }

    fn coalesce_if_needed(&mut self) {
        if self.rects.len() <= self.max_rects {
            return;
        }
        if let Some(bounds) = self.bounding_rect() {
            self.rects.clear();
            self.rects.push(bounds);
        }
    }
}

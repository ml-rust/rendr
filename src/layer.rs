//! Retained layer-tree scene graph with automatic dirty-region invalidation.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::damage::DamageTracker;
use crate::dtype::ColorRgba;
use crate::error::RendrError;
use crate::geometry::{ClipShape, RectF, Transform2D};

/// Unique identifier for a layer inside a [`LayerTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LayerId(pub u64);

/// Porter-Duff / separable blend mode applied when compositing a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BlendMode {
    /// Standard source-over blending.
    #[default]
    Normal,
    /// Multiplies source and destination linear color channels.
    Multiply,
    /// Inverse-multiplies source and destination linear color channels.
    Screen,
}

/// Optional filter applied to the destination pixels behind a layer.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum BackdropFilter {
    /// No backdrop filtering.
    #[default]
    None,
    /// Separable box blur over the layer's destination region.
    Blur {
        /// Blur radius in pixels.
        radius_px: f32,
    },
}

/// Single color stop in a linear or radial gradient.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradientStop {
    /// Normalized position along the gradient axis in `[0.0, 1.0]`.
    pub offset: f32,
    /// Linear RGBA color at this stop.
    pub color: ColorRgba,
}

impl GradientStop {
    /// Creates a gradient stop at `offset` with `color`.
    #[must_use]
    pub const fn new(offset: f32, color: ColorRgba) -> Self {
        Self { offset, color }
    }
}

/// Drop shadow parameters attached to a [`LayerContent::RoundedBox`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxShadow {
    /// Horizontal offset in local pixels.
    pub offset_x: f32,
    /// Vertical offset in local pixels.
    pub offset_y: f32,
    /// Softness radius in local pixels.
    pub blur_radius: f32,
    /// Outward expansion of the shadow shape before blurring.
    pub spread: f32,
    /// Linear RGBA shadow color.
    pub color: ColorRgba,
}

impl BoxShadow {
    /// Computes the maximum outward paint expansion required for this shadow.
    #[must_use]
    pub fn expansion(self) -> f32 {
        let blur = self.blur_radius.max(0.0);
        let spread = self.spread.max(0.0);
        self.offset_x.abs().max(self.offset_y.abs()) + spread + blur * 2.0
    }
}

/// Visual payload rendered by a single retained layer.
#[derive(Debug, Clone, PartialEq)]
pub enum LayerContent {
    /// Uniform solid color fill (honors layer `corner_radius`).
    SolidColor(ColorRgba),
    /// Anti-aliased rounded rectangle with optional border and soft drop shadow.
    RoundedBox {
        /// Interior fill color.
        fill: ColorRgba,
        /// Border thickness in local pixels (`<= 0.0` disables the border).
        border_width: f32,
        /// Border stroke color.
        border_color: ColorRgba,
        /// Optional drop shadow rendered beneath the box.
        shadow: Option<BoxShadow>,
    },
    /// Multi-stop linear gradient defined in local layer coordinates.
    LinearGradient {
        /// Gradient start point in local pixels.
        start: [f32; 2],
        /// Gradient end point in local pixels.
        end: [f32; 2],
        /// Ordered gradient color stops.
        stops: Vec<GradientStop>,
    },
    /// Multi-stop radial gradient defined in local layer coordinates.
    RadialGradient {
        /// Gradient center in local pixels.
        center: [f32; 2],
        /// Outer radius in local pixels.
        radius: f32,
        /// Ordered gradient color stops.
        stops: Vec<GradientStop>,
    },
    /// Tightly packed 8-bit sRGB RGBA image buffer (`width * height * 4` bytes).
    ImageRgba {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
        /// Interleaved RGBA bytes in sRGB space.
        pixels: Arc<[u8]>,
    },
    /// Zero-copy planar YUV 4:2:0 video frame (compatible with `vidr` output planes).
    VideoPlaneYuv {
        /// Luma frame width in pixels.
        width: u32,
        /// Luma frame height in pixels.
        height: u32,
        /// Full-resolution luma plane (`width * height` bytes).
        y: Arc<[u8]>,
        /// Half-resolution Cb chroma plane (`ceil(width/2) * ceil(height/2)` bytes).
        u: Arc<[u8]>,
        /// Half-resolution Cr chroma plane (`ceil(width/2) * ceil(height/2)` bytes).
        v: Arc<[u8]>,
        /// Uses BT.601 color matrix when `true`, or BT.709 when `false`.
        bt601: bool,
    },
}

impl LayerContent {
    /// Validates structural invariants of this content payload.
    pub fn validate(&self) -> Result<(), RendrError> {
        match self {
            Self::SolidColor(color) => {
                if !color_is_finite(*color) {
                    return Err(RendrError::NonFiniteGeometry);
                }
                Ok(())
            }
            Self::RoundedBox {
                fill,
                border_width,
                border_color,
                shadow,
            } => {
                if !(color_is_finite(*fill)
                    && border_width.is_finite()
                    && color_is_finite(*border_color))
                {
                    return Err(RendrError::NonFiniteGeometry);
                }
                if let Some(s) = shadow
                    && !(s.offset_x.is_finite()
                        && s.offset_y.is_finite()
                        && s.blur_radius.is_finite()
                        && s.spread.is_finite()
                        && color_is_finite(s.color))
                {
                    return Err(RendrError::NonFiniteGeometry);
                }
                Ok(())
            }
            Self::LinearGradient { start, end, stops } => {
                if !(start[0].is_finite()
                    && start[1].is_finite()
                    && end[0].is_finite()
                    && end[1].is_finite())
                {
                    return Err(RendrError::NonFiniteGeometry);
                }
                validate_gradient_stops(stops, "linear gradient requires at least one stop")
            }
            Self::RadialGradient {
                center,
                radius,
                stops,
            } => {
                if !(center[0].is_finite() && center[1].is_finite() && radius.is_finite()) {
                    return Err(RendrError::NonFiniteGeometry);
                }
                if *radius <= 0.0 {
                    return Err(RendrError::InvalidLayerContent {
                        reason: "radial gradient radius must be positive",
                    });
                }
                validate_gradient_stops(stops, "radial gradient requires at least one stop")
            }
            Self::ImageRgba {
                width,
                height,
                pixels,
            } => validate_image_rgba(*width, *height, pixels.len()),
            Self::VideoPlaneYuv {
                width,
                height,
                y,
                u,
                v,
                ..
            } => validate_yuv420(*width, *height, y.len(), u.len(), v.len()),
        }
    }

    fn shadow_expansion(&self) -> f32 {
        match self {
            Self::RoundedBox {
                shadow: Some(s), ..
            } => s.expansion(),
            _ => 0.0,
        }
    }
}

fn color_is_finite(color: ColorRgba) -> bool {
    color.r.is_finite() && color.g.is_finite() && color.b.is_finite() && color.a.is_finite()
}

fn validate_gradient_stops(
    stops: &[GradientStop],
    empty_reason: &'static str,
) -> Result<(), RendrError> {
    if stops.is_empty() {
        return Err(RendrError::InvalidLayerContent {
            reason: empty_reason,
        });
    }
    for stop in stops {
        if !stop.offset.is_finite() || !color_is_finite(stop.color) {
            return Err(RendrError::NonFiniteGeometry);
        }
    }
    Ok(())
}

fn validate_image_rgba(width: u32, height: u32, actual: usize) -> Result<(), RendrError> {
    if width == 0 || height == 0 {
        return Err(RendrError::InvalidDimensions { width, height });
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or(RendrError::AllocationOverflow {
            width,
            height,
            channels: 4,
        })?;
    if actual != expected {
        return Err(RendrError::InvalidBufferLength { expected, actual });
    }
    Ok(())
}

fn validate_yuv420(
    width: u32,
    height: u32,
    y_len: usize,
    u_len: usize,
    v_len: usize,
) -> Result<(), RendrError> {
    if width == 0 || height == 0 {
        return Err(RendrError::InvalidDimensions { width, height });
    }
    let y_expected =
        (width as usize)
            .checked_mul(height as usize)
            .ok_or(RendrError::AllocationOverflow {
                width,
                height,
                channels: 1,
            })?;
    if y_len != y_expected {
        return Err(RendrError::InvalidBufferLength {
            expected: y_expected,
            actual: y_len,
        });
    }
    let cw = width.div_ceil(2) as usize;
    let ch = height.div_ceil(2) as usize;
    let c_expected = cw.checked_mul(ch).ok_or(RendrError::AllocationOverflow {
        width: cw as u32,
        height: ch as u32,
        channels: 1,
    })?;
    if u_len != c_expected {
        return Err(RendrError::InvalidBufferLength {
            expected: c_expected,
            actual: u_len,
        });
    }
    if v_len != c_expected {
        return Err(RendrError::InvalidBufferLength {
            expected: c_expected,
            actual: v_len,
        });
    }
    Ok(())
}

/// Retained scene-graph node describing visual geometry, style, and content.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    /// Unique layer identifier.
    pub id: LayerId,
    /// Optional parent layer identifier.
    pub parent: Option<LayerId>,
    /// Ordered child layer identifiers.
    pub children: Vec<LayerId>,
    /// Sibling stacking order (higher values draw on top).
    pub z_index: i32,
    /// Local bounding rectangle before transform and scroll offset.
    pub bounds: RectF,
    /// Uniform corner radius in local pixels.
    pub corner_radius: f32,
    /// Local-to-parent affine transform.
    pub transform: Transform2D,
    /// Scroll offset applied to child layers in local pixels.
    pub scroll_offset: [f32; 2],
    /// Group opacity multiplier in `[0.0, 1.0]`.
    pub opacity: f32,
    /// Blend mode applied against the destination surface.
    pub blend_mode: BlendMode,
    /// Optional clip shape in local coordinates (applied to this layer and descendants).
    pub clip: ClipShape,
    /// Optional filter applied to destination pixels behind this layer.
    pub backdrop_filter: BackdropFilter,
    /// Visual payload rendered for this layer.
    pub content: LayerContent,
    /// When `false`, this layer and its descendants are skipped during compositing.
    pub visible: bool,
}

impl Layer {
    /// Creates a visible layer with default identity transform, opacity `1.0`, and `Normal` blend.
    #[must_use]
    pub fn new(id: LayerId, bounds: RectF, content: LayerContent) -> Self {
        Self {
            id,
            parent: None,
            children: Vec::new(),
            z_index: 0,
            bounds,
            corner_radius: 0.0,
            transform: Transform2D::IDENTITY,
            scroll_offset: [0.0, 0.0],
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            clip: ClipShape::None,
            backdrop_filter: BackdropFilter::None,
            content,
            visible: true,
        }
    }

    fn validate(&self) -> Result<(), RendrError> {
        if !self.bounds.is_finite()
            || !self.corner_radius.is_finite()
            || !self.transform.is_finite()
            || !self.scroll_offset[0].is_finite()
            || !self.scroll_offset[1].is_finite()
            || !self.opacity.is_finite()
        {
            return Err(RendrError::NonFiniteGeometry);
        }
        match self.clip {
            ClipShape::None => {}
            ClipShape::Rect(r) => {
                if !r.is_finite() {
                    return Err(RendrError::NonFiniteGeometry);
                }
            }
            ClipShape::RoundedRect(rr) => {
                if !rr.rect.is_finite() || !rr.radius.is_finite() {
                    return Err(RendrError::NonFiniteGeometry);
                }
            }
        }
        if let BackdropFilter::Blur { radius_px } = self.backdrop_filter {
            if !radius_px.is_finite() {
                return Err(RendrError::NonFiniteGeometry);
            }
            if radius_px < 0.0 {
                return Err(RendrError::InvalidLayerContent {
                    reason: "backdrop blur radius must be non-negative",
                });
            }
        }
        self.content.validate()
    }
}

/// Flattened layer entry produced by `z_index`-ordered traversal of a [`LayerTree`].
#[derive(Debug, Clone)]
pub struct ResolvedLayer {
    /// Source layer identifier.
    pub id: LayerId,
    /// Accumulated local-to-world affine transform.
    pub world_transform: Transform2D,
    /// World-space paint bounds (expanded for shadows and AA).
    pub world_paint_bounds: RectF,
    /// Local bounding rectangle.
    pub bounds: RectF,
    /// Uniform corner radius in local pixels.
    pub corner_radius: f32,
    /// Accumulated effective opacity in `[0.0, 1.0]`.
    pub opacity: f32,
    /// Blend mode applied when compositing this layer.
    pub blend_mode: BlendMode,
    /// Active world-space clip shapes accumulated from ancestors and self.
    pub clips: Vec<ClipShape>,
    /// Optional backdrop filter applied behind this layer.
    pub backdrop_filter: BackdropFilter,
    /// Layer content payload.
    pub content: LayerContent,
}

/// Retained scene graph maintaining layers, hierarchy, z-ordering, and dirty regions.
#[derive(Debug, Clone, Default)]
pub struct LayerTree {
    layers: BTreeMap<LayerId, Layer>,
    root: Option<LayerId>,
    damage: DamageTracker,
}

impl LayerTree {
    /// Creates an empty layer tree.
    #[must_use]
    pub fn new() -> Self {
        Self {
            layers: BTreeMap::new(),
            root: None,
            damage: DamageTracker::new(),
        }
    }

    /// Returns the root layer identifier, if one is assigned.
    #[must_use]
    pub const fn root(&self) -> Option<LayerId> {
        self.root
    }

    /// Returns the number of layers stored in the tree.
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Returns `true` when the tree contains no layers.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Returns `true` when no regions are dirty (idle frame, `0 fps`).
    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.damage.is_empty()
    }

    /// Returns a reference to the internal [`DamageTracker`].
    #[must_use]
    pub const fn damage(&self) -> &DamageTracker {
        &self.damage
    }

    /// Drains and returns all pending dirty world-space rectangles.
    #[must_use]
    pub fn take_damage(&mut self) -> Vec<RectF> {
        self.damage.take()
    }

    /// Clears all pending dirty regions.
    pub fn clear_damage(&mut self) {
        self.damage.clear();
    }

    /// Marks an arbitrary world-space rectangle dirty.
    pub fn mark_dirty(&mut self, rect: RectF) {
        self.damage.mark_rect(rect);
    }

    /// Marks the entire `width x height` surface dirty.
    pub fn mark_all_dirty(&mut self, width: u32, height: u32) {
        self.damage
            .mark_rect(RectF::new(0.0, 0.0, width as f32, height as f32));
    }

    /// Returns an immutable reference to a layer by identifier.
    #[must_use]
    pub fn get(&self, id: LayerId) -> Option<&Layer> {
        self.layers.get(&id)
    }

    /// Assigns the root layer identifier.
    pub fn set_root(&mut self, id: LayerId) -> Result<(), RendrError> {
        if !self.layers.contains_key(&id) {
            return Err(RendrError::LayerNotFound(id));
        }
        self.root = Some(id);
        self.invalidate_subtree(id);
        Ok(())
    }

    /// Inserts or replaces a layer in the tree and marks its world paint bounds dirty.
    ///
    /// If the tree has no root yet and the layer has no parent, it becomes the root.
    pub fn insert(&mut self, mut layer: Layer) -> Result<LayerId, RendrError> {
        layer.validate()?;
        let id = layer.id;
        if let Some(parent_id) = layer.parent {
            if parent_id == id {
                return Err(RendrError::InvalidLayerContent {
                    reason: "layer parent cannot form a cycle",
                });
            }
            if !self.layers.contains_key(&parent_id) {
                return Err(RendrError::LayerNotFound(parent_id));
            }
            let mut cur = Some(parent_id);
            for _ in 0..=self.layers.len() {
                let Some(nid) = cur else {
                    break;
                };
                if nid == id {
                    return Err(RendrError::InvalidLayerContent {
                        reason: "layer parent cannot form a cycle",
                    });
                }
                cur = self.layers.get(&nid).and_then(|l| l.parent);
            }
        }
        let existing = self
            .layers
            .get(&id)
            .map(|old| (old.parent, old.children.clone()));
        if let Some((old_parent, existing_children)) = existing {
            self.invalidate_subtree(id);
            if old_parent != layer.parent
                && let Some(old_pid) = old_parent
                && let Some(old_p) = self.layers.get_mut(&old_pid)
            {
                old_p.children.retain(|child| *child != id);
            }
            layer.children = existing_children;
        } else {
            layer.children.clear();
        }
        if let Some(parent_id) = layer.parent
            && let Some(parent) = self.layers.get_mut(&parent_id)
            && !parent.children.contains(&id)
        {
            parent.children.push(id);
        }
        if self.root.is_none() && layer.parent.is_none() {
            self.root = Some(id);
        }
        self.layers.insert(id, layer);
        self.invalidate_subtree(id);
        Ok(id)
    }

    /// Inserts a child layer attached to `parent`.
    pub fn insert_with_parent(
        &mut self,
        parent: LayerId,
        mut layer: Layer,
    ) -> Result<LayerId, RendrError> {
        layer.parent = Some(parent);
        self.insert(layer)
    }

    /// Updates a layer's affine transform and invalidates old and new subtree bounds.
    pub fn update_transform(
        &mut self,
        id: LayerId,
        transform: Transform2D,
    ) -> Result<(), RendrError> {
        if !transform.is_finite() {
            return Err(RendrError::NonFiniteGeometry);
        }
        if !self.layers.contains_key(&id) {
            return Err(RendrError::LayerNotFound(id));
        }
        self.invalidate_subtree(id);
        if let Some(layer) = self.layers.get_mut(&id) {
            layer.transform = transform;
        }
        self.invalidate_subtree(id);
        Ok(())
    }

    /// Updates a layer's scroll offset and invalidates only affected scrolled bounds.
    pub fn update_scroll(
        &mut self,
        id: LayerId,
        scroll_offset: [f32; 2],
    ) -> Result<(), RendrError> {
        if !scroll_offset[0].is_finite() || !scroll_offset[1].is_finite() {
            return Err(RendrError::NonFiniteGeometry);
        }
        let Some(old_offset) = self.layers.get(&id).map(|l| l.scroll_offset) else {
            return Err(RendrError::LayerNotFound(id));
        };
        if (old_offset[0] - scroll_offset[0]).abs() <= f32::EPSILON
            && (old_offset[1] - scroll_offset[1]).abs() <= f32::EPSILON
        {
            return Ok(());
        }
        let world_clip = self.world_clip_bounds(id);
        if let Some(clip_rect) = world_clip {
            self.damage.mark_rect(clip_rect);
            if let Some(layer) = self.layers.get_mut(&id) {
                layer.scroll_offset = scroll_offset;
            }
            return Ok(());
        }
        self.invalidate_children(id);
        if let Some(layer) = self.layers.get_mut(&id) {
            layer.scroll_offset = scroll_offset;
        }
        self.invalidate_children(id);
        Ok(())
    }

    /// Updates a layer's group opacity and invalidates its subtree.
    pub fn update_opacity(&mut self, id: LayerId, opacity: f32) -> Result<(), RendrError> {
        if !opacity.is_finite() {
            return Err(RendrError::NonFiniteGeometry);
        }
        let Some(layer) = self.layers.get_mut(&id) else {
            return Err(RendrError::LayerNotFound(id));
        };
        let clamped = opacity.clamp(0.0, 1.0);
        if (layer.opacity - clamped).abs() <= f32::EPSILON {
            return Ok(());
        }
        layer.opacity = clamped;
        self.invalidate_subtree(id);
        Ok(())
    }

    /// Replaces a layer's content payload and invalidates old and new paint bounds.
    pub fn update_content(&mut self, id: LayerId, content: LayerContent) -> Result<(), RendrError> {
        content.validate()?;
        if !self.layers.contains_key(&id) {
            return Err(RendrError::LayerNotFound(id));
        }
        self.invalidate_single(id);
        if let Some(layer) = self.layers.get_mut(&id) {
            layer.content = content;
        }
        self.invalidate_single(id);
        Ok(())
    }

    /// Updates a layer's local bounding rectangle and invalidates old and new bounds.
    pub fn update_bounds(&mut self, id: LayerId, bounds: RectF) -> Result<(), RendrError> {
        if !bounds.is_finite() {
            return Err(RendrError::NonFiniteGeometry);
        }
        if !self.layers.contains_key(&id) {
            return Err(RendrError::LayerNotFound(id));
        }
        self.invalidate_single(id);
        if let Some(layer) = self.layers.get_mut(&id) {
            layer.bounds = bounds;
        }
        self.invalidate_single(id);
        Ok(())
    }

    /// Updates a layer's visibility flag and invalidates its subtree when changed.
    pub fn update_visible(&mut self, id: LayerId, visible: bool) -> Result<(), RendrError> {
        let Some(prev) = self.layers.get(&id).map(|l| l.visible) else {
            return Err(RendrError::LayerNotFound(id));
        };
        if prev == visible {
            return Ok(());
        }
        self.invalidate_subtree(id);
        if let Some(layer) = self.layers.get_mut(&id) {
            layer.visible = visible;
        }
        Ok(())
    }

    /// Removes a layer and its descendants from the tree, invalidating their former bounds.
    pub fn remove(&mut self, id: LayerId) -> Result<Layer, RendrError> {
        if !self.layers.contains_key(&id) {
            return Err(RendrError::LayerNotFound(id));
        }
        self.invalidate_subtree(id);
        let removed = self
            .layers
            .remove(&id)
            .ok_or(RendrError::LayerNotFound(id))?;
        if let Some(parent_id) = removed.parent
            && let Some(parent) = self.layers.get_mut(&parent_id)
        {
            parent.children.retain(|child| *child != id);
        }
        if self.root == Some(id) {
            self.root = None;
        }
        let mut stack = removed.children.clone();
        while let Some(child_id) = stack.pop() {
            if let Some(child) = self.layers.remove(&child_id) {
                stack.extend(child.children);
            }
        }
        Ok(removed)
    }

    /// Traverses visible layers in deterministic `z_index` order with resolved world state.
    #[must_use]
    pub fn ordered_layers(&self) -> Vec<ResolvedLayer> {
        let mut out = Vec::new();
        let Some(root_id) = self.root else {
            return out;
        };
        self.collect_ordered(root_id, Transform2D::IDENTITY, 1.0, &[], &mut out);
        out
    }

    fn collect_ordered(
        &self,
        id: LayerId,
        parent_transform: Transform2D,
        parent_opacity: f32,
        parent_clips: &[ClipShape],
        out: &mut Vec<ResolvedLayer>,
    ) {
        let Some(layer) = self.layers.get(&id) else {
            return;
        };
        if !layer.visible {
            return;
        }
        let world_transform = parent_transform.compose(layer.transform);
        let effective_opacity = (parent_opacity * layer.opacity).clamp(0.0, 1.0);
        if effective_opacity <= 0.0 {
            return;
        }
        let mut clips = parent_clips.to_vec();
        if !matches!(layer.clip, ClipShape::None) {
            clips.push(layer.clip.transformed(world_transform));
        }
        let expansion = layer.content.shadow_expansion() + 1.5;
        let world_paint_bounds = intersect_clip_bounds(
            world_transform.transform_rect(layer.bounds.expand(expansion)),
            &clips,
        );
        if !world_paint_bounds.is_empty() {
            out.push(ResolvedLayer {
                id,
                world_transform,
                world_paint_bounds,
                bounds: layer.bounds,
                corner_radius: layer.corner_radius,
                opacity: effective_opacity,
                blend_mode: layer.blend_mode,
                clips: clips.clone(),
                backdrop_filter: layer.backdrop_filter,
                content: layer.content.clone(),
            });
        }
        let child_transform = world_transform.compose(Transform2D::translate(
            -layer.scroll_offset[0],
            -layer.scroll_offset[1],
        ));
        let mut children: Vec<(i32, LayerId)> = layer
            .children
            .iter()
            .filter_map(|cid| self.layers.get(cid).map(|c| (c.z_index, *cid)))
            .collect();
        children.sort_unstable();
        for (_, child_id) in children {
            self.collect_ordered(child_id, child_transform, effective_opacity, &clips, out);
        }
    }

    fn world_transform_of(&self, id: LayerId) -> Transform2D {
        let mut chain = Vec::new();
        let mut cur = Some(id);
        let mut steps = 0usize;
        while let Some(nid) = cur {
            if steps > self.layers.len() {
                break;
            }
            if let Some(layer) = self.layers.get(&nid) {
                chain.push(nid);
                cur = layer.parent;
            } else {
                break;
            }
            steps += 1;
        }
        let mut transform = Transform2D::IDENTITY;
        for nid in chain.into_iter().rev() {
            if let Some(layer) = self.layers.get(&nid) {
                transform = transform.compose(layer.transform);
                if nid != id {
                    transform = transform.compose(Transform2D::translate(
                        -layer.scroll_offset[0],
                        -layer.scroll_offset[1],
                    ));
                }
            }
        }
        transform
    }

    fn world_clip_bounds(&self, id: LayerId) -> Option<RectF> {
        let layer = self.layers.get(&id)?;
        let clip_rect = layer.clip.bounds()?;
        let world_tf = self.world_transform_of(id);
        Some(world_tf.transform_rect(clip_rect).expand(1.0))
    }

    fn invalidate_single(&mut self, id: LayerId) {
        let Some(layer) = self.layers.get(&id) else {
            return;
        };
        let expansion = layer.content.shadow_expansion() + 1.5;
        let local = layer.bounds.expand(expansion);
        let world_tf = self.world_transform_of(id);
        let world_rect = world_tf.transform_rect(local);
        self.damage.mark_rect(world_rect);
    }

    fn invalidate_children(&mut self, id: LayerId) {
        let Some(children) = self.layers.get(&id).map(|l| l.children.clone()) else {
            return;
        };
        for child_id in children {
            self.invalidate_subtree(child_id);
        }
    }

    fn invalidate_subtree(&mut self, id: LayerId) {
        let mut stack = vec![id];
        while let Some(nid) = stack.pop() {
            self.invalidate_single(nid);
            if let Some(layer) = self.layers.get(&nid) {
                stack.extend_from_slice(&layer.children);
            }
        }
    }
}

fn intersect_clip_bounds(mut rect: RectF, clips: &[ClipShape]) -> RectF {
    for clip in clips {
        if let Some(clip_rect) = clip.bounds() {
            rect = rect
                .intersection(clip_rect.expand(1.0))
                .unwrap_or(RectF::EMPTY);
            if rect.is_empty() {
                break;
            }
        }
    }
    rect
}

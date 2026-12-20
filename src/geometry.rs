//! 2D geometry primitives, rounded-rect signed distance fields, and affine transforms.

/// Axis-aligned rectangle in logical floating-point pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RectF {
    /// Left edge coordinate.
    pub x: f32,
    /// Top edge coordinate.
    pub y: f32,
    /// Width of the rectangle.
    pub width: f32,
    /// Height of the rectangle.
    pub height: f32,
}

impl RectF {
    /// Empty rectangle at the origin.
    pub const EMPTY: Self = Self::new(0.0, 0.0, 0.0, 0.0);

    /// Creates a rectangle from origin and size.
    #[must_use]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Creates a rectangle from minimum and maximum coordinates.
    #[must_use]
    pub fn from_min_max(min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> Self {
        let w = (max_x - min_x).max(0.0);
        let h = (max_y - min_y).max(0.0);
        Self::new(min_x, min_y, w, h)
    }

    /// Left edge coordinate.
    #[must_use]
    pub const fn min_x(self) -> f32 {
        self.x
    }

    /// Top edge coordinate.
    #[must_use]
    pub const fn min_y(self) -> f32 {
        self.y
    }

    /// Right edge coordinate.
    #[must_use]
    pub fn max_x(self) -> f32 {
        self.x + self.width
    }

    /// Bottom edge coordinate.
    #[must_use]
    pub fn max_y(self) -> f32 {
        self.y + self.height
    }

    /// Returns `true` when all components are finite numbers.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
    }

    /// Returns `true` when width or height is non-positive or non-finite.
    #[must_use]
    pub fn is_empty(self) -> bool {
        !self.is_finite() || self.width <= 0.0 || self.height <= 0.0
    }

    /// Returns `true` if `self` and `other` overlap with positive area.
    #[must_use]
    pub fn intersects(self, other: Self) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        self.min_x() < other.max_x()
            && self.max_x() > other.min_x()
            && self.min_y() < other.max_y()
            && self.max_y() > other.min_y()
    }

    /// Returns the overlapping region between `self` and `other`, if non-empty.
    #[must_use]
    pub fn intersection(self, other: Self) -> Option<Self> {
        if !self.intersects(other) {
            return None;
        }
        let rect = Self::from_min_max(
            self.min_x().max(other.min_x()),
            self.min_y().max(other.min_y()),
            self.max_x().min(other.max_x()),
            self.max_y().min(other.max_y()),
        );
        if rect.is_empty() { None } else { Some(rect) }
    }

    /// Returns the smallest rectangle containing both `self` and `other`.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Self::from_min_max(
            self.min_x().min(other.min_x()),
            self.min_y().min(other.min_y()),
            self.max_x().max(other.max_x()),
            self.max_y().max(other.max_y()),
        )
    }

    /// Expands all four sides outward by `margin`.
    #[must_use]
    pub fn expand(self, margin: f32) -> Self {
        if self.is_empty() {
            return self;
        }
        let m = margin.max(0.0);
        Self::new(
            self.x - m,
            self.y - m,
            self.width + 2.0 * m,
            self.height + 2.0 * m,
        )
    }

    /// Translates the rectangle by `(dx, dy)`.
    #[must_use]
    pub fn translate(self, dx: f32, dy: f32) -> Self {
        Self::new(self.x + dx, self.y + dy, self.width, self.height)
    }

    /// Returns `true` when `(px, py)` lies inside the half-open rectangle.
    #[must_use]
    pub fn contains_point(self, px: f32, py: f32) -> bool {
        !self.is_empty()
            && px >= self.min_x()
            && px < self.max_x()
            && py >= self.min_y()
            && py < self.max_y()
    }

    /// Clamps this rectangle to integer pixel bounds `[x0, y0, x1, y1)` within `(max_w, max_h)`.
    #[must_use]
    pub fn to_pixel_bounds(self, max_w: u32, max_h: u32) -> Option<(u32, u32, u32, u32)> {
        if self.is_empty() || max_w == 0 || max_h == 0 {
            return None;
        }
        let fw = max_w as f32;
        let fh = max_h as f32;
        let x0 = self.min_x().floor().clamp(0.0, fw) as u32;
        let y0 = self.min_y().floor().clamp(0.0, fh) as u32;
        let x1 = self.max_x().ceil().clamp(0.0, fw) as u32;
        let y1 = self.max_y().ceil().clamp(0.0, fh) as u32;
        if x1 <= x0 || y1 <= y0 {
            None
        } else {
            Some((x0, y0, x1, y1))
        }
    }
}

/// Axis-aligned rectangle with uniform corner radius.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RoundedRectF {
    /// Outer bounding box.
    pub rect: RectF,
    /// Corner radius clamped to half the shorter edge during evaluation.
    pub radius: f32,
}

impl RoundedRectF {
    /// Creates a rounded rectangle from a bounding box and corner radius.
    #[must_use]
    pub fn new(rect: RectF, radius: f32) -> Self {
        Self {
            rect,
            radius: radius.max(0.0),
        }
    }

    /// Creates a sharp-cornered rounded rectangle.
    #[must_use]
    pub const fn from_rect(rect: RectF) -> Self {
        Self { rect, radius: 0.0 }
    }

    /// Effective corner radius clamped to half the shorter edge.
    #[must_use]
    pub fn clamped_radius(self) -> f32 {
        let max_r = 0.5 * self.rect.width.min(self.rect.height).max(0.0);
        self.radius.clamp(0.0, max_r)
    }

    /// Exact signed distance from `(px, py)` to the rounded-rectangle boundary.
    ///
    /// Negative values are inside, `0.0` is on the boundary, positive values are outside.
    #[must_use]
    pub fn signed_distance(self, px: f32, py: f32) -> f32 {
        let r = self.clamped_radius();
        let half_w = 0.5 * self.rect.width;
        let half_h = 0.5 * self.rect.height;
        let cx = self.rect.x + half_w;
        let cy = self.rect.y + half_h;
        let qx = (px - cx).abs() - (half_w - r);
        let qy = (py - cy).abs() - (half_h - r);
        let outside_x = qx.max(0.0);
        let outside_y = qy.max(0.0);
        let outside = (outside_x * outside_x + outside_y * outside_y).sqrt();
        let inside = qx.max(qy).min(0.0);
        outside + inside - r
    }

    /// Anti-aliased coverage in `[0.0, 1.0]` using a 1-pixel SDF transition band.
    #[must_use]
    pub fn coverage(self, px: f32, py: f32) -> f32 {
        if self.rect.is_empty() {
            return 0.0;
        }
        let d = self.signed_distance(px, py);
        (0.5 - d).clamp(0.0, 1.0)
    }
}

/// 2x3 affine transformation matrix mapping `(x, y)` to `(a*x + c*y + tx, b*x + d*y + ty)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform2D {
    /// Horizontal scale component.
    pub a: f32,
    /// Vertical skew component.
    pub b: f32,
    /// Horizontal skew component.
    pub c: f32,
    /// Vertical scale component.
    pub d: f32,
    /// Horizontal translation component.
    pub tx: f32,
    /// Vertical translation component.
    pub ty: f32,
}

impl Default for Transform2D {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform2D {
    /// Identity transform leaving all points unchanged.
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        tx: 0.0,
        ty: 0.0,
    };

    /// Creates a pure translation transform.
    #[must_use]
    pub const fn translate(tx: f32, ty: f32) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx,
            ty,
        }
    }

    /// Creates a pure scale transform.
    #[must_use]
    pub const fn scale(sx: f32, sy: f32) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            tx: 0.0,
            ty: 0.0,
        }
    }

    /// Creates a rotation transform by `radians` counter-clockwise in standard math coords.
    #[must_use]
    pub fn rotate(radians: f32) -> Self {
        let (sin, cos) = radians.sin_cos();
        Self {
            a: cos,
            b: sin,
            c: -sin,
            d: cos,
            tx: 0.0,
            ty: 0.0,
        }
    }

    /// Returns `true` when all matrix entries are finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.a.is_finite()
            && self.b.is_finite()
            && self.c.is_finite()
            && self.d.is_finite()
            && self.tx.is_finite()
            && self.ty.is_finite()
    }

    /// Composes `self * other` (applies `other` first, then `self`).
    #[must_use]
    pub fn compose(self, other: Self) -> Self {
        Self {
            a: self.a * other.a + self.c * other.b,
            b: self.b * other.a + self.d * other.b,
            c: self.a * other.c + self.c * other.d,
            d: self.b * other.c + self.d * other.d,
            tx: self.a * other.tx + self.c * other.ty + self.tx,
            ty: self.b * other.tx + self.d * other.ty + self.ty,
        }
    }

    /// Determinant of the linear 2x2 submatrix.
    #[must_use]
    pub fn determinant(self) -> f32 {
        self.a * self.d - self.b * self.c
    }

    /// Returns the inverse affine transform, or `None` when singular.
    #[must_use]
    pub fn invert(self) -> Option<Self> {
        let det = self.determinant();
        if !det.is_finite() || det.abs() <= 1.0e-8 {
            return None;
        }
        let inv = 1.0 / det;
        let a = self.d * inv;
        let b = -self.b * inv;
        let c = -self.c * inv;
        let d = self.a * inv;
        let inv_tf = Self {
            a,
            b,
            c,
            d,
            tx: -(a * self.tx + c * self.ty),
            ty: -(b * self.tx + d * self.ty),
        };
        inv_tf.is_finite().then_some(inv_tf)
    }

    /// Transforms a 2D point by this matrix.
    #[must_use]
    pub fn transform_point(self, pt: [f32; 2]) -> [f32; 2] {
        [
            self.a * pt[0] + self.c * pt[1] + self.tx,
            self.b * pt[0] + self.d * pt[1] + self.ty,
        ]
    }

    /// Returns the axis-aligned bounding box of a transformed rectangle.
    #[must_use]
    pub fn transform_rect(self, rect: RectF) -> RectF {
        if rect.is_empty() {
            return RectF::EMPTY;
        }
        let corners = [
            self.transform_point([rect.min_x(), rect.min_y()]),
            self.transform_point([rect.max_x(), rect.min_y()]),
            self.transform_point([rect.min_x(), rect.max_y()]),
            self.transform_point([rect.max_x(), rect.max_y()]),
        ];
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for [x, y] in corners {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        RectF::from_min_max(min_x, min_y, max_x, max_y)
    }
}

/// Optional clipping geometry applied to a layer subtree.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ClipShape {
    /// No additional clipping.
    #[default]
    None,
    /// Axis-aligned rectangular clip in world coordinates.
    Rect(RectF),
    /// Anti-aliased rounded-rectangle clip in world coordinates.
    RoundedRect(RoundedRectF),
}

impl ClipShape {
    /// Anti-aliased clip coverage in `[0.0, 1.0]` at world point `(px, py)`.
    #[must_use]
    pub fn coverage(self, px: f32, py: f32) -> f32 {
        match self {
            Self::None => 1.0,
            Self::Rect(r) => {
                if r.contains_point(px, py) {
                    1.0
                } else {
                    0.0
                }
            }
            Self::RoundedRect(rr) => rr.coverage(px, py),
        }
    }

    /// Bounding rectangle of the clip shape, if bounded.
    #[must_use]
    pub const fn bounds(self) -> Option<RectF> {
        match self {
            Self::None => None,
            Self::Rect(r) => Some(r),
            Self::RoundedRect(rr) => Some(rr.rect),
        }
    }

    /// Transforms this clip shape into world space using `transform`.
    #[must_use]
    pub fn transformed(self, transform: Transform2D) -> Self {
        match self {
            Self::None => Self::None,
            Self::Rect(r) => Self::Rect(transform.transform_rect(r)),
            Self::RoundedRect(rr) => {
                let scale = transform
                    .a
                    .hypot(transform.b)
                    .max(transform.c.hypot(transform.d));
                Self::RoundedRect(RoundedRectF::new(
                    transform.transform_rect(rr.rect),
                    rr.radius * scale,
                ))
            }
        }
    }
}

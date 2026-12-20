//! Small 2D vector and rectangle types. World units are centimetres.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct V2 {
    pub x: f32,
    pub y: f32,
}

impl V2 {
    pub const ZERO: V2 = V2 { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        V2 { x, y }
    }
    #[inline]
    pub fn dot(self, o: V2) -> f32 {
        self.x * o.x + self.y * o.y
    }
    #[inline]
    pub fn cross(self, o: V2) -> f32 {
        self.x * o.y - self.y * o.x
    }
    #[inline]
    pub fn len2(self) -> f32 {
        self.dot(self)
    }
    #[inline]
    pub fn len(self) -> f32 {
        self.len2().sqrt()
    }
    #[inline]
    pub fn dist(self, o: V2) -> f32 {
        (self - o).len()
    }
    #[inline]
    pub fn dist2(self, o: V2) -> f32 {
        (self - o).len2()
    }
    /// Unit vector, or zero for a (near) zero vector.
    #[inline]
    pub fn norm(self) -> V2 {
        let l = self.len();
        if l > 1e-12 { self / l } else { V2::ZERO }
    }
    /// Rotated 90 degrees counter-clockwise.
    #[inline]
    pub fn perp(self) -> V2 {
        V2::new(-self.y, self.x)
    }
    #[inline]
    pub fn lerp(self, o: V2, t: f32) -> V2 {
        self + (o - self) * t
    }
    #[inline]
    pub fn mid(self, o: V2) -> V2 {
        V2::new(0.5 * (self.x + o.x), 0.5 * (self.y + o.y))
    }
    #[inline]
    pub const fn splat(v: f32) -> V2 {
        V2 { x: v, y: v }
    }
    /// Componentwise minimum.
    #[inline]
    pub fn min(self, o: V2) -> V2 {
        V2::new(self.x.min(o.x), self.y.min(o.y))
    }
    /// Componentwise maximum.
    #[inline]
    pub fn max(self, o: V2) -> V2 {
        V2::new(self.x.max(o.x), self.y.max(o.y))
    }
    /// Each component held within `[lo, hi]`. Never panics: with `lo` above
    /// `hi` the result is `hi`.
    #[inline]
    pub fn clamp(self, lo: V2, hi: V2) -> V2 {
        self.max(lo).min(hi)
    }
}

impl Add for V2 {
    type Output = V2;
    #[inline]
    fn add(self, o: V2) -> V2 {
        V2::new(self.x + o.x, self.y + o.y)
    }
}
impl Sub for V2 {
    type Output = V2;
    #[inline]
    fn sub(self, o: V2) -> V2 {
        V2::new(self.x - o.x, self.y - o.y)
    }
}
impl Mul<f32> for V2 {
    type Output = V2;
    #[inline]
    fn mul(self, s: f32) -> V2 {
        V2::new(self.x * s, self.y * s)
    }
}
impl Div<f32> for V2 {
    type Output = V2;
    #[inline]
    fn div(self, s: f32) -> V2 {
        V2::new(self.x / s, self.y / s)
    }
}
impl Neg for V2 {
    type Output = V2;
    #[inline]
    fn neg(self) -> V2 {
        V2::new(-self.x, -self.y)
    }
}
impl AddAssign for V2 {
    #[inline]
    fn add_assign(&mut self, o: V2) {
        self.x += o.x;
        self.y += o.y;
    }
}
impl SubAssign for V2 {
    #[inline]
    fn sub_assign(&mut self, o: V2) {
        self.x -= o.x;
        self.y -= o.y;
    }
}
impl MulAssign<f32> for V2 {
    #[inline]
    fn mul_assign(&mut self, s: f32) {
        self.x *= s;
        self.y *= s;
    }
}

/// Axis-aligned rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub min: V2,
    pub max: V2,
}

impl Rect {
    pub const EMPTY: Rect = Rect { min: V2::new(f32::INFINITY, f32::INFINITY), max: V2::new(f32::NEG_INFINITY, f32::NEG_INFINITY) };

    pub fn new(min: V2, max: V2) -> Self {
        Rect { min, max }
    }
    pub fn of_points(pts: &[V2]) -> Self {
        let mut r = Rect::EMPTY;
        for &p in pts {
            r.include(p);
        }
        r
    }
    #[inline]
    pub fn include(&mut self, p: V2) {
        self.min.x = self.min.x.min(p.x);
        self.min.y = self.min.y.min(p.y);
        self.max.x = self.max.x.max(p.x);
        self.max.y = self.max.y.max(p.y);
    }
    pub fn union(self, o: Rect) -> Rect {
        Rect::new(V2::new(self.min.x.min(o.min.x), self.min.y.min(o.min.y)), V2::new(self.max.x.max(o.max.x), self.max.y.max(o.max.y)))
    }
    pub fn expand(self, d: f32) -> Rect {
        Rect::new(V2::new(self.min.x - d, self.min.y - d), V2::new(self.max.x + d, self.max.y + d))
    }
    #[inline]
    pub fn contains(&self, p: V2) -> bool {
        p.x >= self.min.x && p.x <= self.max.x && p.y >= self.min.y && p.y <= self.max.y
    }
    #[inline]
    pub fn overlaps(&self, o: &Rect) -> bool {
        self.min.x <= o.max.x && o.min.x <= self.max.x && self.min.y <= o.max.y && o.min.y <= self.max.y
    }
    #[cfg(test)]
    pub fn width(&self) -> f32 {
        self.max.x - self.min.x
    }
    pub fn center(&self) -> V2 {
        self.min.mid(self.max)
    }
}

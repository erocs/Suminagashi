//! Closed-form marbling maps from Lu, Jaffer et al., "Mathematical Marbling"
//! (IEEE CG&A 2012). They are exact and area preserving.
//!
//! The simulation uses `drop_push` to open the landing disc of a new drop, and
//! the tests use these maps as oracles for the physical flow.

use super::geom::V2;

/// Moves `p` outward from a drop of radius `r` landing at `c`. Every curve not
/// containing `c` keeps its enclosed area; every curve containing `c` gains
/// exactly `pi r^2`.
#[inline]
pub fn drop_push(p: V2, c: V2, r: f32) -> V2 {
    let dx = (p.x - c.x) as f64;
    let dy = (p.y - c.y) as f64;
    let d2 = dx * dx + dy * dy;
    if d2 < 1e-24 {
        return V2::new(c.x + r, c.y);
    }
    let s = (1.0 + (r as f64 * r as f64) / d2).sqrt();
    V2::new((c.x as f64 + dx * s) as f32, (c.y as f64 + dy * s) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::contour::{Contour, signed_area};

    #[test]
    fn drop_preserves_area_of_outside_curves() {
        let c = Contour::circle(V2::new(3.0, 1.0), 1.0, 0.0005);
        let before = signed_area(&c.pts);
        let moved: Vec<V2> = c.pts.iter().map(|&p| drop_push(p, V2::new(0.0, 0.0), 1.2)).collect();
        let after = signed_area(&moved);
        // Chordal polygons are not exactly preserved; the curve is.
        assert!((after - before).abs() / before < 2e-3, "{before} -> {after}");
    }

    #[test]
    fn drop_grows_enclosing_curves_by_disc_area() {
        let c = Contour::circle(V2::new(0.2, -0.1), 2.0, 0.0005);
        let before = signed_area(&c.pts);
        let r = 0.7f32;
        let moved: Vec<V2> = c.pts.iter().map(|&p| drop_push(p, V2::new(0.0, 0.0), r)).collect();
        let after = signed_area(&moved);
        let gain = std::f64::consts::PI * (r as f64).powi(2);
        assert!(((after - before) - gain).abs() / gain < 5e-3, "gain {} vs {gain}", after - before);
    }
}

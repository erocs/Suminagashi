//! Vector prints: each film as a filled path, in painter's order, simplified
//! to well under the width of a printed dot.

use super::Print;
use crate::sim::geom::V2;
use crate::sim::paint::linear_to_srgb;
use crate::sim::{TRAY_H, TRAY_W};
use std::fmt::Write;

/// Largest distance a simplified outline may stray from the film's, cm.
pub const TOLERANCE: f32 = 0.002;

fn hex(c: [f32; 3]) -> String {
    let b = |x: f32| (linear_to_srgb(x.clamp(0.0, 1.0)) * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", b(c[0]), b(c[1]), b(c[2]))
}

fn seg_dist2(p: V2, a: V2, b: V2) -> f32 {
    let ab = b - a;
    let l2 = ab.dot(ab);
    let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    p.dist2(a + ab * t)
}

/// Douglas-Peucker on a closed outline: the indices of the points kept.
pub fn simplify(pts: &[V2], tol: f32) -> Vec<usize> {
    let n = pts.len();
    if n < 4 {
        return (0..n).collect();
    }
    // Split the loop at point 0 and the point farthest from it.
    let far = (1..n).max_by(|&i, &j| pts[i].dist2(pts[0]).total_cmp(&pts[j].dist2(pts[0]))).unwrap_or(n / 2);
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[far] = true;
    let tol2 = tol * tol;
    let mut stack = vec![(0, far), (far, n)];
    while let Some((a, b)) = stack.pop() {
        if b - a < 2 {
            continue;
        }
        let (pa, pb) = (pts[a], pts[b % n]);
        let (mut worst, mut at) = (0.0, a);
        for (i, &p) in pts.iter().enumerate().take(b).skip(a + 1) {
            let d = seg_dist2(p, pa, pb);
            if d > worst {
                worst = d;
                at = i;
            }
        }
        if worst > tol2 {
            keep[at] = true;
            stack.push((a, at));
            stack.push((at, b));
        }
    }
    (0..n).filter(|&i| keep[i]).collect()
}

/// The print as an SVG document, 1 user unit = 1 cm, mirrored like the paper.
pub fn svg(print: &Print) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}cm" height="{h}cm" viewBox="0 0 {w} {h}">"#,
        w = TRAY_W,
        h = TRAY_H
    );
    let _ = writeln!(s, r#"<rect width="{TRAY_W}" height="{TRAY_H}" fill="{}"/>"#, hex(print.paper.colour));
    let _ = writeln!(s, r#"<g transform="matrix(-1 0 0 1 {TRAY_W} 0)">"#);
    for (pts, colour) in print.scene.films() {
        let keep = simplify(pts, TOLERANCE);
        if keep.len() < 3 {
            continue;
        }
        let _ = write!(s, r#"<path fill="{}" d="M"#, hex(colour));
        for (k, &i) in keep.iter().enumerate() {
            let p = pts[i];
            let _ = write!(s, "{}{:.3} {:.3}", if k == 1 { "L" } else { " " }, p.x, p.y);
        }
        s.push_str("Z\"/>\n");
    }
    s.push_str("</g>\n</svg>\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simplify_keeps_corners_and_drops_collinear_points() {
        // A square with many points along each side.
        let mut pts = Vec::new();
        let corners = [V2::new(0.0, 0.0), V2::new(1.0, 0.0), V2::new(1.0, 1.0), V2::new(0.0, 1.0)];
        for k in 0..4 {
            let (a, b) = (corners[k], corners[(k + 1) % 4]);
            for i in 0..25 {
                pts.push(a.lerp(b, i as f32 / 25.0));
            }
        }
        let keep = simplify(&pts, 1e-4);
        let kept: Vec<V2> = keep.iter().map(|&i| pts[i]).collect();
        assert_eq!(kept.len(), 4, "{kept:?}");
        for c in corners {
            assert!(kept.iter().any(|p| p.dist(c) < 1e-6), "lost corner {c:?}");
        }
    }

    #[test]
    fn simplify_stays_within_tolerance_of_a_circle() {
        let n = 2000;
        let pts: Vec<V2> = (0..n)
            .map(|i| {
                let (s, c) = (i as f32 / n as f32 * std::f32::consts::TAU).sin_cos();
                V2::new(c, s) * 3.0
            })
            .collect();
        let tol = 0.002;
        let keep = simplify(&pts, tol);
        assert!(keep.len() < n / 4, "kept {} of {n}", keep.len());
        for w in 0..keep.len() {
            let (a, b) = (keep[w], keep[(w + 1) % keep.len()]);
            let end = if b > a { b } else { b + n };
            for i in a + 1..end {
                let d = seg_dist2(pts[i % n], pts[a], pts[b]).sqrt();
                assert!(d <= tol * 1.001, "point {i} is {d} from its chord");
            }
        }
    }
}

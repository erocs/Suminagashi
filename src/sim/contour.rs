//! Closed polylines that track ink-film boundaries (front tracking).
//!
//! A contour is the boundary of one floating film. The flow that moves it is a
//! diffeomorphism, so a contour stays a single simple closed curve forever, no
//! matter how often it is combed.
//!
//! Every edge carries a *material* midpoint that rides the flow with the
//! vertices. An edge is split where its midpoint drifts more than `tol` off the
//! chord, and new points come from the quadratic through the edge's three
//! material points. Bending is therefore measured against the true curve, so
//! many small per-step bends can never add up unnoticed (which they did when
//! each step only checked the image of last step's chord).

use super::geom::{Rect, V2};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct Contour {
    pub pts: Vec<V2>,
    /// `mids[i]` is a material point on the curve between `pts[i]` and
    /// `pts[i + 1]`, near the middle of that stretch.
    pub mids: Vec<V2>,
    pub bbox: Rect,
}

#[derive(Clone, Copy, Debug)]
pub struct RefineParams {
    /// Largest allowed distance from an edge's chord to its material midpoint,
    /// in cm.
    pub tol: f32,
    /// Edges longer than this are always split, in cm.
    pub max_edge: f32,
    /// Edges shorter than this are never split, in cm.
    pub min_edge: f32,
    /// Decimation never takes a contour below this many points.
    pub min_points: usize,
    /// Deepest recursive split of one edge in a single step.
    pub max_depth: u32,
}

impl Default for RefineParams {
    fn default() -> Self {
        RefineParams { tol: 0.0015, max_edge: 0.2, min_edge: 0.002, min_points: 12, max_depth: 6 }
    }
}

const PAR_CHUNK: usize = 4096;

impl Contour {
    /// A contour whose edges start out straight (midpoints on the chords).
    #[cfg(test)]
    pub fn new(pts: Vec<V2>) -> Self {
        let n = pts.len();
        let mids = (0..n).map(|i| pts[i].mid(pts[(i + 1) % n])).collect();
        let bbox = Rect::of_points(&pts);
        Contour { pts, mids, bbox }
    }

    /// Counter-clockwise circle sampled so its chord sagitta stays below `tol`.
    pub fn circle(c: V2, r: f32, tol: f32) -> Self {
        let chord = (8.0 * r * tol).sqrt().max(1e-5);
        let n = ((std::f32::consts::TAU * r / chord).ceil() as usize).clamp(24, 4096);
        let at = |k: f64| {
            let a = std::f64::consts::TAU * k / n as f64;
            V2::new(c.x + r * a.cos() as f32, c.y + r * a.sin() as f32)
        };
        let pts: Vec<V2> = (0..n).map(|i| at(i as f64)).collect();
        let mids = (0..n).map(|i| at(i as f64 + 0.5)).collect();
        let bbox = Rect::of_points(&pts);
        Contour { pts, mids, bbox }
    }

    /// Moves the contour through the flow map `f`, splitting edges that bend.
    pub fn advect_refine<F: Fn(V2) -> V2 + Sync>(&mut self, f: &F, rp: &RefineParams) {
        let (pts, mids) = map_edges(&self.pts, &self.mids, |q, q2, out| split_adv(f, q, q2, rp, 0, out), f);
        self.pts = pts;
        self.mids = mids;
    }

    /// Pushes the contour out of a landing disc (centre `c`, radius `r`)
    /// through `f`, which must be the drop map about `c` (optionally followed
    /// by any injective map that barely moves points).
    pub fn push_refine<F: Fn(V2) -> V2 + Sync>(&mut self, c: V2, r: f32, f: &F, rp: &RefineParams) {
        let (pts, mids) = map_edges(&self.pts, &self.mids, |q, q2, out| split_push(f, c, r, q, q2, rp, 0, out), f);
        self.pts = pts;
        self.mids = mids;
    }

    /// Removes vertices where the curve is flat: the vertex and both material
    /// midpoints around it lie within `tol / 2` of the merged chord. Never
    /// removes two neighbours in one pass, so repeated calls converge gently.
    pub fn decimate(&mut self, rp: &RefineParams) {
        let n = self.pts.len();
        if n <= rp.min_points {
            return;
        }
        let half = rp.tol * 0.5;
        let mut pts: Vec<V2> = Vec::with_capacity(n);
        let mut mids: Vec<V2> = Vec::with_capacity(n);
        let mut removed_prev = false;
        let mut remaining = n;
        for i in 0..n {
            let v = self.pts[i];
            if i > 0 && !removed_prev && remaining > rp.min_points {
                let prev = *pts.last().unwrap();
                let next = self.pts[(i + 1) % n];
                let (m1, m2) = (*mids.last().unwrap(), self.mids[i]);
                let ab = next - prev;
                let l2 = ab.len2();
                if l2 < rp.max_edge * rp.max_edge
                    && l2 > 1e-20
                    && point_segment_dist(v, prev, next) < half
                    && point_segment_dist(m1, prev, next) < half
                    && point_segment_dist(m2, prev, next) < half
                {
                    let off = |p: V2| ((p - prev).dot(ab) / l2 - 0.5).abs();
                    let best = [m1, v, m2].into_iter().min_by(|a, b| off(*a).total_cmp(&off(*b))).unwrap();
                    if off(best) <= 0.25 {
                        *mids.last_mut().unwrap() = best;
                        removed_prev = true;
                        remaining -= 1;
                        continue;
                    }
                }
            }
            removed_prev = false;
            pts.push(v);
            mids.push(self.mids[i]);
        }
        self.pts = pts;
        self.mids = mids;
    }

    pub fn update_bbox(&mut self) {
        self.bbox = if self.pts.len() >= PAR_CHUNK {
            self.pts.par_chunks(PAR_CHUNK).map(Rect::of_points).reduce(|| Rect::EMPTY, Rect::union)
        } else {
            Rect::of_points(&self.pts)
        };
    }

    pub fn contains(&self, p: V2) -> bool {
        self.bbox.contains(p) && contains(&self.pts, p)
    }

    #[cfg(test)]
    pub fn perimeter(&self) -> f64 {
        let n = self.pts.len();
        (0..n).map(|i| self.pts[i].dist(self.pts[(i + 1) % n]) as f64).sum()
    }
}

/// Shoelace area in f64, positive for counter-clockwise curves.
pub fn signed_area(pts: &[V2]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let o = pts[0];
    let sum_range = |range: std::ops::Range<usize>| -> f64 {
        let mut s = 0.0f64;
        for i in range {
            let a = pts[i] - o;
            let b = pts[(i + 1) % n] - o;
            s += a.x as f64 * b.y as f64 - b.x as f64 * a.y as f64;
        }
        s
    };
    let s = if n >= PAR_CHUNK * 2 {
        (0..n.div_ceil(PAR_CHUNK)).into_par_iter().map(|c| sum_range(c * PAR_CHUNK..((c + 1) * PAR_CHUNK).min(n))).sum()
    } else {
        sum_range(0..n)
    };
    0.5 * s
}

/// Even-odd point-in-polygon test, with the edge intersection done in f64.
pub fn contains(pts: &[V2], p: V2) -> bool {
    let n = pts.len();
    if n < 3 {
        return false;
    }
    let (px, py) = (p.x as f64, p.y as f64);
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = pts[i];
        let b = pts[j];
        if (a.y > p.y) != (b.y > p.y) {
            let (ax, ay, bx, by) = (a.x as f64, a.y as f64, b.x as f64, b.y as f64);
            let x = ax + (py - ay) * (bx - ax) / (by - ay);
            if px < x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Distance from `p` to segment `ab`.
#[inline]
pub fn point_segment_dist(p: V2, a: V2, b: V2) -> f32 {
    let ab = b - a;
    let l2 = ab.len2();
    if l2 <= 1e-20 {
        return p.dist(a);
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    p.dist(a + ab * t)
}

/// Point at parameter `t` on the quadratic through `q[0]` (t = 0), `q[1]`
/// (t = 1/2) and `q[2]` (t = 1).
#[inline]
fn quad(q: [V2; 3], t: f32) -> V2 {
    let la = (1.0 - t) * (1.0 - 2.0 * t);
    let lm = 4.0 * t * (1.0 - t);
    let lb = t * (2.0 * t - 1.0);
    q[0] * la + q[1] * lm + q[2] * lb
}

/// Whether chord `a`–`b` with material midpoint `m` represents its stretch of
/// curve well enough: not too long, not bent by more than `tol`, and with the
/// midpoint still near the middle (so the quadratic through the three stays a
/// fair stand-in for the curve).
#[inline]
fn edge_ok(a: V2, m: V2, b: V2, rp: &RefineParams) -> bool {
    let ab = b - a;
    let l2 = ab.len2();
    if l2 > rp.max_edge * rp.max_edge {
        return false;
    }
    if l2 < rp.min_edge * rp.min_edge {
        return true;
    }
    let t = (m - a).dot(ab) / l2;
    let dev = ab.cross(m - a).abs() / l2.sqrt();
    dev <= rp.tol && (0.2..=0.8).contains(&t)
}

#[derive(Default)]
struct EdgeOut {
    pts: Vec<V2>,
    mids: Vec<V2>,
}

impl EdgeOut {
    #[inline]
    fn edge(&mut self, a: V2, m: V2) {
        self.pts.push(a);
        self.mids.push(m);
    }
}

/// Maps every edge `(pts[i], mids[i], pts[i+1])` and its image through
/// `split`, which emits the image edges. Runs in parallel chunks when long.
fn map_edges<F, S>(pts: &[V2], mids: &[V2], split: S, f: &F) -> (Vec<V2>, Vec<V2>)
where
    F: Fn(V2) -> V2 + Sync,
    S: Fn([V2; 3], [V2; 3], &mut EdgeOut) + Sync,
{
    let n = pts.len();
    let run = |start: usize, end: usize| -> EdgeOut {
        let cap = (end - start) * 5 / 4 + 4;
        let mut out = EdgeOut { pts: Vec::with_capacity(cap), mids: Vec::with_capacity(cap) };
        let mut a2 = f(pts[start]);
        for i in start..end {
            let (a, m, b) = (pts[i], mids[i], pts[(i + 1) % n]);
            let b2 = f(b);
            split([a, m, b], [a2, f(m), b2], &mut out);
            a2 = b2;
        }
        out
    };
    if n >= PAR_CHUNK * 2 {
        let parts: Vec<EdgeOut> =
            (0..n.div_ceil(PAR_CHUNK)).into_par_iter().map(|k| run(k * PAR_CHUNK, ((k + 1) * PAR_CHUNK).min(n))).collect();
        let total = parts.iter().map(|p| p.pts.len()).sum();
        let mut out = EdgeOut { pts: Vec::with_capacity(total), mids: Vec::with_capacity(total) };
        for p in parts {
            out.pts.extend_from_slice(&p.pts);
            out.mids.extend_from_slice(&p.mids);
        }
        (out.pts, out.mids)
    } else {
        let out = run(0, n);
        (out.pts, out.mids)
    }
}

/// Emits the image of the edge with material points `q` (images `q2`),
/// halving it about its midpoint until every piece is `edge_ok`.
fn split_adv<F: Fn(V2) -> V2>(f: &F, q: [V2; 3], q2: [V2; 3], rp: &RefineParams, depth: u32, out: &mut EdgeOut) {
    if depth >= rp.max_depth || edge_ok(q2[0], q2[1], q2[2], rp) {
        out.edge(q2[0], q2[1]);
        return;
    }
    let l = quad(q, 0.25);
    let r = quad(q, 0.75);
    split_adv(f, [q[0], l, q[1]], [q2[0], f(l), q2[1]], rp, depth + 1, out);
    split_adv(f, [q[1], r, q[2]], [q2[1], f(r), q2[2]], rp, depth + 1, out);
}

/// Like `split_adv`, but for a map that is radial about `c` and pushes
/// everything out of the disc of radius `r` (a landing drop). The split point
/// bisects the angle about `c` rather than the edge, so an edge that passes
/// right by `c` still wraps cleanly around the disc, and no image chord cuts
/// into the disc further than `tol / 2`.
#[allow(clippy::too_many_arguments)]
fn split_push<F: Fn(V2) -> V2>(f: &F, c: V2, r: f32, q: [V2; 3], q2: [V2; 3], rp: &RefineParams, depth: u32, out: &mut EdgeOut) {
    let [a2, m2, b2] = q2;
    let done = depth >= 24
        || a2.dist2(b2) < 0.25 * rp.min_edge * rp.min_edge
        || (edge_ok(a2, m2, b2, rp) && point_segment_dist(c, a2, b2) >= r - 0.5 * rp.tol);
    if done {
        out.edge(a2, m2);
        return;
    }
    let (a, b) = (q[0], q[2]);
    let (da, db) = (a - c, b - c);
    let angle = da.cross(db).abs().atan2(da.dot(db));
    let t = if angle > 1e-3 {
        let dir = da.norm() + db.norm();
        let ab = b - a;
        let den = dir.cross(ab);
        if dir.len2() < 1e-6 || den.abs() < 1e-12 {
            ((c - a).dot(ab) / ab.len2().max(1e-30)).clamp(0.02, 0.98)
        } else {
            (dir.cross(c - a) / den).clamp(0.02, 0.98)
        }
    } else {
        0.5
    };
    let s = quad(q, t);
    let s2 = if t == 0.5 { m2 } else { f(s) };
    let ml = quad(q, 0.5 * t);
    let mr = quad(q, 0.5 + 0.5 * t);
    split_push(f, c, r, [a, ml, s], [a2, f(ml), s2], rp, depth + 1, out);
    split_push(f, c, r, [s, mr, b], [s2, f(mr), b2], rp, depth + 1, out);
}

#[cfg(test)]
/// Checks a set of closed polylines for any proper crossing between edges.
/// O(E log E)-ish uniform-grid broad phase. Used by invariant tests and the
/// debug overlay.
pub fn count_crossings(contours: &[&[V2]], cell: f32) -> usize {
    find_crossings(contours, cell).len()
}

#[cfg(test)]
/// Every pair of crossing edges, as `((contour, edge), (contour, edge))`.
pub fn find_crossings(contours: &[&[V2]], cell: f32) -> Vec<((u32, u32), (u32, u32))> {
    use std::collections::HashMap;
    let mut grid: HashMap<(i32, i32), Vec<(u32, u32)>> = HashMap::new();
    for (ci, c) in contours.iter().enumerate() {
        let n = c.len();
        for i in 0..n {
            let a = c[i];
            let b = c[(i + 1) % n];
            let x0 = (a.x.min(b.x) / cell).floor() as i32;
            let x1 = (a.x.max(b.x) / cell).floor() as i32;
            let y0 = (a.y.min(b.y) / cell).floor() as i32;
            let y1 = (a.y.max(b.y) / cell).floor() as i32;
            for gx in x0..=x1 {
                for gy in y0..=y1 {
                    grid.entry((gx, gy)).or_default().push((ci as u32, i as u32));
                }
            }
        }
    }
    let seg = |e: (u32, u32)| {
        let c = contours[e.0 as usize];
        let n = c.len();
        (c[e.1 as usize], c[(e.1 as usize + 1) % n])
    };
    let mut seen = std::collections::HashSet::new();
    for list in grid.values() {
        for i in 0..list.len() {
            for j in i + 1..list.len() {
                let (e1, e2) = (list[i], list[j]);
                if e1.0 == e2.0 {
                    let n = contours[e1.0 as usize].len() as u32;
                    let d = e1.1.abs_diff(e2.1);
                    if d <= 1 || d == n - 1 {
                        continue; // adjacent edges share a vertex
                    }
                }
                let (a, b) = seg(e1);
                let (c, d) = seg(e2);
                if segments_cross(a, b, c, d) {
                    let key = if e1 < e2 { (e1, e2) } else { (e2, e1) };
                    seen.insert(key);
                }
            }
        }
    }
    let mut v: Vec<_> = seen.into_iter().collect();
    v.sort();
    v
}

#[cfg(test)]
fn segments_cross(a: V2, b: V2, c: V2, d: V2) -> bool {
    let o = |p: V2, q: V2, r: V2| -> f64 {
        let (px, py, qx, qy, rx, ry) = (p.x as f64, p.y as f64, q.x as f64, q.y as f64, r.x as f64, r.y as f64);
        (qx - px) * (ry - py) - (qy - py) * (rx - px)
    };
    let d1 = o(a, b, c);
    let d2 = o(a, b, d);
    let d3 = o(c, d, a);
    let d4 = o(c, d, b);
    (d1 > 0.0) != (d2 > 0.0) && (d3 > 0.0) != (d4 > 0.0) && d1 != 0.0 && d2 != 0.0 && d3 != 0.0 && d4 != 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circle_area_and_orientation() {
        let c = Contour::circle(V2::new(5.0, 5.0), 2.0, 0.001);
        let a = signed_area(&c.pts);
        let exact = std::f64::consts::PI * 4.0;
        assert!(a > 0.0, "circle must be counter-clockwise");
        assert!((a - exact).abs() / exact < 1e-3, "area {a} vs {exact}");
        assert!(c.contains(V2::new(5.5, 5.0)));
        assert!(!c.contains(V2::new(7.5, 5.0)));
    }

    #[test]
    fn refine_bounds_hold_under_shear() {
        // A strong shear: x' = x + k*sin(y). Refinement must keep edges short,
        // flat and free of crossings.
        let rp = RefineParams::default();
        let mut c = Contour::circle(V2::new(0.0, 0.0), 1.0, rp.tol);
        let f = |p: V2| V2::new(p.x + 0.4 * (3.0 * p.y).sin(), p.y);
        for _ in 0..4 {
            c.advect_refine(&f, &rp);
            c.decimate(&rp);
        }
        assert_eq!(c.pts.len(), c.mids.len());
        let n = c.pts.len();
        for i in 0..n {
            let a = c.pts[i];
            let b = c.pts[(i + 1) % n];
            assert!(a.dist(b) <= rp.max_edge * 1.0001 + 1e-6, "edge too long");
        }
        assert_eq!(count_crossings(&[c.pts.as_slice()], 0.05), 0);
    }

    /// Distance from `p` to the closed polyline `pts`.
    fn dist_to_poly(p: V2, pts: &[V2]) -> f32 {
        let n = pts.len();
        (0..n).map(|i| point_segment_dist(p, pts[i], pts[(i + 1) % n])).fold(f32::MAX, f32::min)
    }

    #[test]
    fn many_small_steps_do_not_drift() {
        // Differential rotation in tiny steps: each step bends edges far less
        // than tol, but the bends add up. The polyline must still track the
        // exact image of the original circle.
        let rp = RefineParams::default();
        let steps = 400;
        let total = 1.5f32; // radians of extra twist at radius 1
        let rot = |p: V2, k: f32| {
            let r = p.len();
            let a = k * r * r;
            let (s, co) = a.sin_cos();
            V2::new(p.x * co - p.y * s, p.x * s + p.y * co)
        };
        let c0 = V2::new(1.2, 0.0);
        let mut c = Contour::circle(c0, 0.6, rp.tol);
        let step = |p: V2| rot(p, total / steps as f32);
        for k in 0..steps {
            c.advect_refine(&step, &rp);
            if k % 10 == 9 {
                c.decimate(&rp);
            }
        }
        let worst = (0..4000)
            .map(|i| {
                let a = std::f32::consts::TAU * i as f32 / 4000.0;
                let p = c0 + V2::new(a.cos(), a.sin()) * 0.6;
                dist_to_poly(rot(p, total), &c.pts)
            })
            .fold(0.0f32, f32::max);
        assert!(worst < 1.5 * rp.tol, "polyline drifted {worst} from the true curve ({} pts)", c.pts.len());
    }

    #[test]
    fn decimate_removes_collinear() {
        let rp = RefineParams::default();
        let mut pts: Vec<V2> = (0..100).map(|i| V2::new(i as f32 * 0.001, 0.0)).collect();
        pts.extend((0..100).map(|i| V2::new(0.1, i as f32 * 0.001)));
        pts.push(V2::new(0.0, 0.1));
        let before = pts.len();
        let mut c = Contour::new(pts);
        for _ in 0..10 {
            c.decimate(&rp);
        }
        assert_eq!(c.pts.len(), c.mids.len());
        assert!(c.pts.len() < before / 4, "{} -> {}", before, c.pts.len());
    }
}

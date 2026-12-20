//! Pinching off threads.
//!
//! Combing stretches films into threads that keep getting longer and thinner.
//! Long before a thread disappears from view it is narrower than the contour
//! tolerance, so its shape is no longer really tracked, yet both of its sides
//! still carry a vertex every millimetre or so. This module cuts a film across
//! every neck narrower than a set width and drops the pieces that are nothing
//! but thread. Fat beads that hung on a thread survive as films of their own.
//!
//! Only a film's own outline is measured: the width across the film's
//! polygon, films floating in it included. Each cut is a short chord inside
//! the film that crosses neither its outline, nor its other cuts, nor any film
//! floating in it, so outlines still never cross.

use super::contour::{Contour, signed_area};
use super::geom::{Rect, V2};
use super::raster::NONE;
use super::region::Region;
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;

/// Side of a grid cell of the edge index, cm.
const CELL: f32 = 0.05;
/// Cells across and down the key space (covers 51.2 cm).
const SPAN: u32 = 1024;
/// A thread's partner point must be at least this many times further away
/// along the outline than across it, so the sides of a bend or the flanks of
/// a blunt tip do not count as a thread.
const ARC_RATIO: f64 = 4.0;
/// Pieces smaller than a disc this many thread widths across are dropped.
const SPECK: f64 = 4.0;
/// Films are checked again once their outline has grown by this fraction.
const GROWTH: f64 = 0.125;
/// Films with fewer points than this are never checked.
const MIN_POINTS: usize = 32;
/// A fat run of at most this many points between thin ones is thread: in a
/// thread narrower than the outline's own accuracy the two sides cross and
/// odd points fail the test for a partner.
const BLIP: usize = 3;
/// A fat run shorter than this, in widths, between thin ones is thread too: a
/// thread's tip is fat, its points having partners only close along it.
const GAP: f64 = 2.0 * ARC_RATIO;
/// The least share of its film's paint a kept piece gets. A piece whose
/// film is all covered by the films inside it would otherwise get none, and
/// a film with no paint and no hard core has no pressure to balance.
const SHARE_MIN: f64 = 1e-3;

/// Multiplicative hash for packed cell keys.
#[derive(Default)]
struct CellHasher(u64);

impl Hasher for CellHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(self.0 ^ b as u64);
        }
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64);
    }
    fn write_u64(&mut self, x: u64) {
        // splitmix64's finaliser.
        let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.0 = z ^ (z >> 31);
    }
}

type CellMap<V> = HashMap<u32, V, BuildHasherDefault<CellHasher>>;

#[inline]
fn cell_of(p: V2) -> (u32, u32) {
    let c = |x: f32| (x / CELL).floor().clamp(0.0, (SPAN - 1) as f32) as u32;
    (c(p.x), c(p.y))
}

/// The edges of one closed outline, bucketed by grid cell.
pub struct EdgeIndex {
    cells: CellMap<(u32, u32)>,
    edges: Vec<u32>,
}

impl EdgeIndex {
    pub fn new(pts: &[V2]) -> Self {
        let n = pts.len();
        let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(2 * n);
        for k in 0..n {
            let (a, b) = (pts[k], pts[(k + 1) % n]);
            let (c0, c1) = (cell_of(a.min(b)), cell_of(a.max(b)));
            for cy in c0.1..=c1.1 {
                for cx in c0.0..=c1.0 {
                    pairs.push((cy * SPAN + cx, k as u32));
                }
            }
        }
        pairs.sort_unstable();
        let mut cells = CellMap::default();
        let mut s = 0;
        while s < pairs.len() {
            let key = pairs[s].0;
            let mut e = s + 1;
            while e < pairs.len() && pairs[e].0 == key {
                e += 1;
            }
            cells.insert(key, (s as u32, e as u32));
            s = e;
        }
        EdgeIndex { cells, edges: pairs.into_iter().map(|p| p.1).collect() }
    }

    /// Calls `f` with every edge that may touch the box `lo..hi` (some more
    /// than once).
    #[inline]
    fn near(&self, lo: V2, hi: V2, mut f: impl FnMut(usize)) {
        let (c0, c1) = (cell_of(lo), cell_of(hi));
        for cy in c0.1..=c1.1 {
            for cx in c0.0..=c1.0 {
                if let Some(&(s, e)) = self.cells.get(&(cy * SPAN + cx)) {
                    for &k in &self.edges[s as usize..e as usize] {
                        f(k as usize);
                    }
                }
            }
        }
    }

    /// Whether segment `ab` touches an edge of `pts` that `skip` allows.
    fn hits(&self, pts: &[V2], a: V2, b: V2, skip: impl Fn(usize) -> bool) -> bool {
        let n = pts.len();
        let mut hit = false;
        self.near(a.min(b), a.max(b), |k| {
            if !hit && !skip(k) && segments_touch(a, b, pts[k], pts[(k + 1) % n]) {
                hit = true;
            }
        });
        hit
    }
}

#[inline]
fn orient(a: V2, b: V2, c: V2) -> f64 {
    let (ax, ay) = (a.x as f64, a.y as f64);
    (b.x as f64 - ax) * (c.y as f64 - ay) - (b.y as f64 - ay) * (c.x as f64 - ax)
}

/// Whether closed segments `ab` and `cd` share a point.
fn segments_touch(a: V2, b: V2, c: V2, d: V2) -> bool {
    let (lo1, hi1, lo2, hi2) = (a.min(b), a.max(b), c.min(d), c.max(d));
    if hi1.x < lo2.x || hi2.x < lo1.x || hi1.y < lo2.y || hi2.y < lo1.y {
        return false;
    }
    let (o1, o2) = (orient(a, b, c), orient(a, b, d));
    let (o3, o4) = (orient(c, d, a), orient(c, d, b));
    o1 * o2 <= 0.0 && o3 * o4 <= 0.0
}

/// A film floating inside the one being pinched: no cut may touch it.
pub struct Inside<'a> {
    pub pts: &'a [V2],
    pub bbox: Rect,
    /// Its edge index, built when first needed.
    pub index: &'a OnceLock<EdgeIndex>,
}

/// A point on an outline: edge `edge` at parameter `t`.
#[derive(Clone, Copy, Debug)]
struct OnEdge {
    edge: usize,
    t: f32,
    p: V2,
}

/// Whether the segment from vertex `i` to `q` touches the outline anywhere
/// but at its own two ends.
fn blocked(pts: &[V2], index: &EdgeIndex, i: usize, q: OnEdge) -> bool {
    let n = pts.len();
    let j = q.edge;
    let skip =
        |k: usize| k == i || (k + 1) % n == i || k == j || (q.t <= 1e-4 && (k + 1) % n == j) || (q.t >= 1.0 - 1e-4 && k == (j + 1) % n);
    index.hits(pts, pts[i], q.p, skip)
}

/// For vertex `i`, the nearest point straight across the film's interior
/// closer than `w`, if the outline is a thread there.
fn partner(pts: &[V2], cum: &[f64], index: &EdgeIndex, sign: f32, i: usize, w: f32) -> Option<OnEdge> {
    let n = pts.len();
    let v = pts[i];
    let prev = pts[(i + n - 1) % n];
    let next = pts[(i + 1) % n];
    let (e1, e2) = (v - prev, next - v);
    let convex = e1.cross(e2) * sign > 0.0;
    let total = cum[n];
    let mut best: Option<OnEdge> = None;
    let mut bd = w;
    let r = V2::new(w, w);
    index.near(v - r, v + r, |k| {
        if k == i || (k + 1) % n == i {
            return;
        }
        let (a, b) = (pts[k], pts[(k + 1) % n]);
        let ab = b - a;
        let l2 = ab.len2();
        let t = if l2 > 1e-20 { ((v - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let q = a + ab * t;
        let d = v.dist(q);
        if d >= bd || d <= 0.0 {
            return;
        }
        // Straight into the film's interior from `v`.
        let dq = q - v;
        let (in1, in2) = (e1.cross(dq) * sign > 0.0, e2.cross(dq) * sign > 0.0);
        if !(if convex { in1 && in2 } else { in1 || in2 }) {
            return;
        }
        let s = cum[k] + t as f64 * (cum[k + 1] - cum[k]);
        let arc = (s - cum[i]).abs();
        if arc.min(total - arc) <= ARC_RATIO * d as f64 {
            return;
        }
        bd = d;
        best = Some(OnEdge { edge: k, t, p: q });
    });
    best.filter(|&q| !blocked(pts, index, i, q))
}

/// Marks as thin the fat runs between thin points that are too short to be
/// anything but thread.
fn fill_blips(thin: &mut [bool], cum: &[f64], w: f32) {
    let n = thin.len();
    let Some(s0) = thin.iter().position(|&t| t) else { return };
    let mut k = 1;
    while k < n {
        if thin[(s0 + k) % n] {
            k += 1;
            continue;
        }
        let start = k;
        while k < n && !thin[(s0 + k) % n] {
            k += 1;
        }
        // Thin on both sides: at offsets start - 1 and k.
        let (a, b) = ((s0 + start - 1) % n, (s0 + k) % n);
        let arc = if b > a { cum[b] - cum[a] } else { cum[n] - cum[a] + cum[b] };
        if k - start <= BLIP || arc < GAP * w as f64 {
            for o in start..k {
                thin[(s0 + o) % n] = true;
            }
        }
    }
}

/// Where the cuts end along an outline: every vertex, each followed by the
/// cut ends on its edge in order. A cut from a vertex starts just after it.
struct Stations {
    pt: Vec<V2>,
    /// The edge each station lies on, and whether it lies at the edge's start.
    edge: Vec<(u32, bool)>,
    vertex: Vec<bool>,
    /// Each cut's two stations.
    ends: Vec<[u32; 2]>,
}

impl Stations {
    fn new(pts: &[V2], cuts: &[[OnEdge; 2]]) -> Self {
        let n = pts.len();
        let mut on_edge: Vec<Vec<(f32, u8, u32)>> = vec![Vec::new(); n];
        for (ci, cut) in cuts.iter().enumerate() {
            for (end, e) in cut.iter().enumerate() {
                on_edge[e.edge].push((e.t, end as u8, ci as u32));
            }
        }
        let cap = n + 2 * cuts.len();
        let mut st = Stations {
            pt: Vec::with_capacity(cap),
            edge: Vec::with_capacity(cap),
            vertex: Vec::with_capacity(cap),
            ends: vec![[0; 2]; cuts.len()],
        };
        for (k, list) in on_edge.iter_mut().enumerate() {
            st.pt.push(pts[k]);
            st.edge.push((k as u32, true));
            st.vertex.push(true);
            list.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
            for &(t, end, ci) in list.iter() {
                st.ends[ci as usize][end as usize] = st.pt.len() as u32;
                st.pt.push(cuts[ci as usize][end as usize].p);
                st.edge.push((k as u32, t <= 0.0));
                st.vertex.push(false);
            }
        }
        st
    }

    /// The faces the cuts flagged in `live` make, as station lists: along
    /// the outline up to a cut, across it, and on along the outline from its
    /// other end. Every station is left along the outline by exactly one face.
    fn faces(&self, live: &[bool]) -> Vec<Vec<u32>> {
        let m = self.pt.len();
        let mut across = vec![u32::MAX; m];
        for (e, _) in self.ends.iter().zip(live).filter(|p| *p.1) {
            across[e[0] as usize] = e[1];
            across[e[1] as usize] = e[0];
        }
        // Stepping on and across is one-to-one, so every walk comes back.
        let mut used = vec![false; m];
        let mut faces = Vec::new();
        for s0 in 0..m {
            if used[s0] {
                continue;
            }
            let mut face = Vec::new();
            let mut s = s0;
            loop {
                used[s] = true;
                face.push(s as u32);
                let t = (s + 1) % m;
                let next = if across[t] != u32::MAX {
                    face.push(t as u32);
                    across[t] as usize
                } else {
                    t
                };
                if next == s0 {
                    break;
                }
                s = next;
            }
            faces.push(face);
        }
        faces
    }

    /// The outline of a face of `c`, or `None` if it has collapsed.
    fn contour(&self, face: &[u32], c: &Contour) -> Option<Contour> {
        let (n, m, fl) = (c.pts.len(), self.pt.len(), face.len());
        let mut fp: Vec<V2> = Vec::with_capacity(fl);
        let mut fm: Vec<V2> = Vec::with_capacity(fl);
        for (k, &a) in face.iter().enumerate() {
            let (a, b) = (a as usize, face[(k + 1) % fl] as usize);
            // A whole original edge keeps its material midpoint; cuts and
            // part edges start out straight.
            let (edge, at_start) = self.edge[a];
            let whole = b == (a + 1) % m && at_start && self.vertex[b] && self.edge[b].0 as usize == (edge as usize + 1) % n;
            fp.push(self.pt[a]);
            fm.push(if whole { c.mids[edge as usize] } else { self.pt[a].mid(self.pt[b]) });
        }
        // Drop the zero-length edges where a cut leaves from a vertex or the
        // outline crossed itself: the edge's first point and its midpoint go.
        let dup: Vec<bool> = (0..fl).map(|k| fp[k].dist2(fp[(k + 1) % fl]) < 1e-14).collect();
        if dup.contains(&true) {
            for v in [&mut fp, &mut fm] {
                let mut d = dup.iter();
                v.retain(|_| !d.next().unwrap());
            }
        }
        if fp.len() < 3 {
            return None;
        }
        let bbox = Rect::of_points(&fp);
        Some(Contour { pts: fp, mids: fm, bbox })
    }
}

/// Where segments `ab` and `cd` cross, as parameters along each; `None` if
/// they do not cross or only touch.
fn crossing(a: V2, b: V2, c: V2, d: V2) -> Option<(f64, f64)> {
    let (lo1, hi1, lo2, hi2) = (a.min(b), a.max(b), c.min(d), c.max(d));
    if hi1.x < lo2.x || hi2.x < lo1.x || hi1.y < lo2.y || hi2.y < lo1.y {
        return None;
    }
    let (o1, o2) = (orient(a, b, c), orient(a, b, d));
    let (o3, o4) = (orient(c, d, a), orient(c, d, b));
    (o1 * o2 < 0.0 && o3 * o4 < 0.0).then(|| (o3 / (o3 - o4), o1 / (o1 - o2)))
}

/// Every place the outline crosses itself, as a cut of no length between
/// the two edges.
fn self_crossings(pts: &[V2], index: &EdgeIndex) -> Vec<[OnEdge; 2]> {
    let n = pts.len();
    let at = |k: usize| {
        let (a, b) = (pts[k], pts[(k + 1) % n]);
        let mut hits: Vec<[OnEdge; 2]> = Vec::new();
        index.near(a.min(b), a.max(b), |j| {
            if j <= k + 1 || (k == 0 && j == n - 1) || hits.iter().any(|h| h[1].edge == j) {
                return;
            }
            if let Some((s, t)) = crossing(a, b, pts[j], pts[(j + 1) % n]) {
                let x = |u: f32, v: f32| (u as f64 + (v as f64 - u as f64) * s) as f32;
                let p = V2::new(x(a.x, b.x), x(a.y, b.y));
                hits.push([OnEdge { edge: k, t: s as f32, p }, OnEdge { edge: j, t: t as f32, p }]);
            }
        });
        hits
    };
    if n >= 4096 { (0..n).into_par_iter().with_min_len(1024).flat_map_iter(at).collect() } else { (0..n).flat_map(at).collect() }
}

/// `c` run the other way round.
fn reversed(c: Contour) -> Contour {
    let n = c.pts.len();
    let mids = (0..n).map(|k| c.mids[(2 * n - 2 - k) % n]).collect();
    let mut pts = c.pts;
    pts.reverse();
    Contour { pts, mids, bbox: c.bbox }
}

fn perimeter(pts: &[V2]) -> f64 {
    let n = pts.len();
    (0..n).map(|k| pts[k].dist(pts[(k + 1) % n]) as f64).sum()
}

/// Smallest piece kept, cm².
fn speck_area(w: f32) -> f64 {
    std::f64::consts::FRAC_PI_4 * (SPECK * w as f64).powi(2)
}

/// Cuts `c` across every neck narrower than `w` and drops the pieces that are
/// all thread, or specks. `index` must index `c.pts`; `inside` are the films
/// floating in this one. Returns `None` when nothing changes, else the
/// surviving pieces (possibly none), each oriented like `c`.
///
/// A thread narrower than the outline's accuracy may have sides that cross.
/// Where they do, the film is first split into the loops the crossings
/// bound, as if pinched to nothing there: a bead beyond an odd number of
/// crossings is wound backwards and is turned round.
pub fn pinch(c: &Contour, w: f32, index: &EdgeIndex, inside: &[Inside]) -> Option<Vec<Contour>> {
    if c.pts.len() < 8 || w <= 0.0 {
        return None;
    }
    let area0 = signed_area(&c.pts);
    if area0 == 0.0 {
        return None;
    }
    let crossings = self_crossings(&c.pts, index);
    if crossings.is_empty() {
        return cut_threads(c, area0, w, index, inside);
    }
    let st = Stations::new(&c.pts, &crossings);
    let speck = speck_area(w);
    let mut kept = Vec::new();
    for face in st.faces(&vec![true; crossings.len()]) {
        let Some(mut l) = st.contour(&face, c) else { continue };
        let mut a = signed_area(&l.pts);
        if a.abs() < speck {
            continue;
        }
        if a * area0 < 0.0 {
            l = reversed(l);
            a = -a;
        }
        let n = l.pts.len();
        if n < 8 {
            // Too few points to look for necks: keep it unless it is thread.
            if 2.0 * a.abs() >= w as f64 * perimeter(&l.pts) {
                kept.push(l);
            }
            continue;
        }
        let index = EdgeIndex::new(&l.pts);
        match cut_threads(&l, a, w, &index, inside) {
            Some(pieces) => kept.extend(pieces),
            None => kept.push(l),
        }
    }
    Some(kept)
}

/// [`pinch`] for an outline that does not cross itself, of signed area
/// `area0`.
fn cut_threads(c: &Contour, area0: f64, w: f32, index: &EdgeIndex, inside: &[Inside]) -> Option<Vec<Contour>> {
    let pts = &c.pts;
    let n = pts.len();
    if n < 8 {
        return None;
    }
    let sign = area0.signum() as f32;
    let mut cum = Vec::with_capacity(n + 1);
    let mut s = 0.0f64;
    cum.push(0.0);
    for k in 0..n {
        s += pts[k].dist(pts[(k + 1) % n]) as f64;
        cum.push(s);
    }
    let partners: Vec<Option<OnEdge>> = if n >= 4096 {
        (0..n).into_par_iter().with_min_len(1024).map(|i| partner(pts, &cum, index, sign, i, w)).collect()
    } else {
        (0..n).map(|i| partner(pts, &cum, index, sign, i, w)).collect()
    };
    let mut thin: Vec<bool> = partners.iter().map(Option::is_some).collect();
    if !thin.contains(&true) {
        return None;
    }
    fill_blips(&mut thin, &cum, w);
    if !thin.contains(&false) {
        return Some(Vec::new());
    }

    // A cut wherever the outline runs from fat into thread.
    let mut chords: Vec<[OnEdge; 2]> = Vec::new();
    let mut grid: CellMap<Vec<u32>> = CellMap::default();
    for i in 0..n {
        if !thin[i] || thin[(i + n - 1) % n] {
            continue;
        }
        let Some(to) = partners[i] else { continue };
        let (a, b) = (pts[i], to.p);
        let bb = Rect::new(a.min(b), a.max(b));
        if inside.iter().any(|f| f.bbox.overlaps(&bb) && f.index.get_or_init(|| EdgeIndex::new(f.pts)).hits(f.pts, a, b, |_| false)) {
            continue;
        }
        let (c0, c1) = (cell_of(bb.min), cell_of(bb.max));
        let clash = (c0.1..=c1.1).any(|cy| {
            (c0.0..=c1.0).any(|cx| {
                grid.get(&(cy * SPAN + cx)).is_some_and(|list| {
                    list.iter().any(|&o| {
                        let o = chords[o as usize];
                        segments_touch(a, b, o[0].p, o[1].p)
                    })
                })
            })
        });
        if clash {
            continue;
        }
        for cy in c0.1..=c1.1 {
            for cx in c0.0..=c1.0 {
                grid.entry(cy * SPAN + cx).or_default().push(chords.len() as u32);
            }
        }
        chords.push([OnEdge { edge: i, t: 0.0, p: a }, to]);
    }
    if chords.is_empty() {
        return None;
    }
    let st = Stations::new(pts, &chords);

    // Cuts must nest along the outline. Two that interleave cross, or one
    // leaves the film where the outline brushes itself; drop the later.
    let mut chord_at = vec![u32::MAX; st.pt.len()];
    for (ci, e) in st.ends.iter().enumerate() {
        chord_at[e[0] as usize] = ci as u32;
        chord_at[e[1] as usize] = ci as u32;
    }
    let mut good = vec![true; chords.len()];
    let mut open = vec![false; chords.len()];
    let mut stack: Vec<u32> = Vec::new();
    for &ci in &chord_at {
        if ci == u32::MAX {
            continue;
        }
        let c = ci as usize;
        if !open[c] {
            open[c] = true;
            stack.push(ci);
        } else if stack.last() == Some(&ci) {
            stack.pop();
        } else {
            good[c] = false;
            let at = stack.iter().rposition(|&o| o == ci).unwrap();
            stack.remove(at);
        }
    }
    let cuts = good.iter().filter(|&&g| g).count();
    if cuts == 0 {
        return None;
    }
    let faces = st.faces(&good);
    if faces.len() != cuts + 1 {
        return None;
    }

    let speck = speck_area(w);
    let mut kept = Vec::new();
    for face in &faces {
        // All thread, however tangled.
        if !face.iter().any(|&s| st.vertex[s as usize] && !thin[st.edge[s as usize].0 as usize]) {
            continue;
        }
        let Some(piece) = st.contour(face, c) else { continue };
        let a = signed_area(&piece.pts);
        if a.abs() < speck {
            continue;
        }
        if a * area0 < 0.0 {
            // A cut left the film after all.
            return None;
        }
        kept.push(piece);
    }
    Some(kept)
}

/// What one round of pinching did.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pinched {
    /// Films checked.
    pub checked: usize,
    /// Films that lost thread but survive, in one or more pieces.
    pub cut: usize,
    /// Pieces those films became.
    pub pieces: usize,
    /// Films removed outright: all thread, or inside thread that was cut off.
    pub dropped: usize,
    /// Dispersant that went with the removed thread, as `eos.n`.
    pub released: f64,
    /// Films left whole because a film inside them ran across a cut.
    pub refused: usize,
}

impl Pinched {
    pub fn changed(&self) -> bool {
        self.cut + self.dropped > 0
    }
}

/// Where a film inside a cut one ends up.
enum Home {
    /// Wholly in this piece.
    In(usize),
    /// In what was thrown away: it is thread itself.
    Gone,
    /// Across a cut, so the film it is in cannot be cut there.
    Across,
}

/// Finds which piece a film inside a cut one lies in. A film that lies
/// wholly in one piece has its box inside that piece's (give or take the
/// outlines' wobble) and most of its outline in it; one point alone cannot be
/// trusted, as outlines stray across each other by up to the refinement
/// tolerance. Chords never touch films inside, but a self-crossing can lie
/// in a thread that a film inside runs through, and splitting there would
/// split that film too.
fn home(inner: &Region, pieces: &[Contour], w: f32) -> Home {
    const SAMPLES: usize = 9;
    let c = &inner.contour;
    let n = c.pts.len();
    if n == 0 {
        return Home::Gone;
    }
    let slack = 4.0 * w;
    let mut best: Option<(usize, usize, f32)> = None;
    for (j, p) in pieces.iter().enumerate() {
        if !p.bbox.overlaps(&c.bbox) {
            continue;
        }
        let votes = (0..SAMPLES).filter(|&s| p.contains(c.pts[s * n / SAMPLES])).count();
        if votes == 0 {
            continue;
        }
        let b = p.bbox;
        let size = (b.max.x - b.min.x) * (b.max.y - b.min.y);
        if best.is_none_or(|(_, v, sz)| votes > v || (votes == v && size > sz)) {
            best = Some((j, votes, size));
        }
    }
    match best {
        Some((j, _, _)) => {
            let b = pieces[j].bbox.expand(slack);
            if b.contains(c.bbox.min) && b.contains(c.bbox.max) { Home::In(j) } else { Home::Across }
        }
        // Only a film as thin as thread can have been inside thread.
        None if 2.0 * inner.area_poly < w as f64 * perimeter(&c.pts) => Home::Gone,
        None => Home::Across,
    }
}

/// Pinches the threads off every awake film whose outline has grown enough
/// since it was last checked. Pieces take the film's place in the drawing
/// order and share its paint and dispersant by visible area, so each keeps
/// the film's thickness and surface pressure. Areas need refreshing after.
pub fn pinch_regions(regions: &mut Vec<Region>, w: f32) -> Pinched {
    let mut out = Pinched::default();
    let nr = regions.len();
    let due: Vec<usize> = (0..nr)
        .filter(|&i| {
            let r = &regions[i];
            let n = r.contour.pts.len();
            r.awake && n >= MIN_POINTS && n as f64 > r.pinched_at as f64 * (1.0 + GROWTH)
        })
        .collect();
    if due.is_empty() || w <= 0.0 {
        return out;
    }
    out.checked = due.len();
    let mut kids: Vec<Vec<u32>> = vec![Vec::new(); nr];
    for (i, r) in regions.iter().enumerate() {
        if r.parent != NONE {
            kids[r.parent as usize].push(i as u32);
        }
    }
    let indexes: Vec<OnceLock<EdgeIndex>> = (0..nr).map(|_| OnceLock::new()).collect();
    let results: Vec<Option<Vec<Contour>>> = {
        let regions = &*regions;
        due.par_iter()
            .map(|&i| {
                let c = &regions[i].contour;
                let index = indexes[i].get_or_init(|| EdgeIndex::new(&c.pts));
                let inside: Vec<Inside> = kids[i]
                    .iter()
                    .map(|&k| {
                        let kc = &regions[k as usize].contour;
                        Inside { pts: &kc.pts, bbox: kc.bbox, index: &indexes[k as usize] }
                    })
                    .collect();
                pinch(c, w, index, &inside)
            })
            .collect()
    };
    drop(indexes);
    for &i in &due {
        regions[i].pinched_at = regions[i].contour.pts.len() as u32;
    }
    if results.iter().all(Option::is_none) {
        return out;
    }

    // Which piece of its film each film inside a cut one lands in.
    let mut dead = vec![false; nr];
    let mut slot = vec![u32::MAX; nr];
    let mut cut: Vec<Option<Vec<Contour>>> = (0..nr).map(|_| None).collect();
    for (&i, res) in due.iter().zip(results) {
        let Some(pieces) = res else { continue };
        let homes: Vec<Home> = kids[i].iter().map(|&k| home(&regions[k as usize], &pieces, w)).collect();
        if homes.iter().any(|h| matches!(h, Home::Across)) {
            out.refused += 1;
            continue;
        }
        if pieces.is_empty() {
            dead[i] = true;
        }
        for (&k, h) in kids[i].iter().zip(homes) {
            match h {
                Home::In(p) => slot[k as usize] = p as u32,
                _ => dead[k as usize] = true,
            }
        }
        cut[i] = Some(pieces);
    }
    // Films inside removed ones go too (parents come first).
    for i in 0..nr {
        let p = regions[i].parent;
        if p != NONE && dead[p as usize] {
            dead[i] = true;
        }
    }

    // Each piece's share of its film: the film's old visible area that lies
    // in it, over all of the film's old visible area.
    let mut shares: Vec<Vec<f64>> = vec![Vec::new(); nr];
    for i in 0..nr {
        let Some(pieces) = &cut[i] else { continue };
        let poly: Vec<f64> = pieces.iter().map(|p| signed_area(&p.pts).abs()).collect();
        let mut vis = poly.clone();
        for &k in &kids[i] {
            if slot[k as usize] != u32::MAX {
                vis[slot[k as usize] as usize] -= regions[k as usize].area_poly;
            }
        }
        let r = &regions[i];
        let mut f: Vec<f64> = if r.area_vis > 1e-12 {
            vis.iter().map(|&v| (v / r.area_vis).max(SHARE_MIN)).collect()
        } else {
            poly.iter().map(|&a| (a / r.area_poly.max(1e-30)).max(SHARE_MIN)).collect()
        };
        let sum: f64 = f.iter().sum();
        if sum > 1.0 {
            f.iter_mut().for_each(|x| *x /= sum);
        }
        shares[i] = f;
    }

    let old = std::mem::take(regions);
    let mut base = vec![NONE; nr];
    let mut was_cut = vec![false; nr];
    for (i, r) in old.into_iter().enumerate() {
        if dead[i] {
            out.dropped += 1;
            out.released += r.eos.n;
            continue;
        }
        let parent = match r.parent {
            NONE => NONE,
            p if was_cut[p as usize] => base[p as usize] + slot[i],
            p => base[p as usize],
        };
        base[i] = regions.len() as u32;
        match cut[i].take() {
            None => regions.push(Region { parent, ..r }),
            Some(pieces) => {
                was_cut[i] = true;
                out.cut += 1;
                out.pieces += pieces.len();
                let f = &shares[i];
                out.released += r.eos.n * (1.0 - f.iter().sum::<f64>()).max(0.0);
                for (c, &f) in pieces.into_iter().zip(f) {
                    let area = signed_area(&c.pts).abs();
                    let mut eos = r.eos;
                    eos.n *= f;
                    eos.a_min *= f;
                    regions.push(Region {
                        pinched_at: c.pts.len() as u32,
                        young: false,
                        contour: c,
                        paint: r.paint.clone(),
                        volume: r.volume * f,
                        eos,
                        parent,
                        area_poly: area,
                        area_vis: area,
                        awake: true,
                        ..r.clone()
                    });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::eos::FilmEos;
    use crate::sim::paint::Paint;
    use crate::sim::region::update_visible_areas;
    use std::f32::consts::{PI, TAU};
    use std::sync::Arc;

    const W: f32 = 0.002;

    /// A disc of radius `r` at `c` with a thread `tw` wide and `len` long
    /// sticking out to the right, counter-clockwise.
    fn tadpole(c: V2, r: f32, tw: f32, len: f32) -> Vec<V2> {
        let h = 0.5 * tw;
        let a0 = (h / r).asin();
        let x0 = c.x + r * a0.cos();
        let steps = (len / 0.05).ceil() as usize;
        let mut pts = Vec::new();
        for k in 0..=steps {
            pts.push(V2::new(x0 + len * k as f32 / steps as f32, c.y - h));
        }
        for k in (0..=steps).rev() {
            pts.push(V2::new(x0 + len * k as f32 / steps as f32, c.y + h));
        }
        arc(&mut pts, c, r, a0, TAU - a0);
        pts
    }

    /// Points strictly between angles `a0` and `a1` on a circle.
    fn arc(pts: &mut Vec<V2>, c: V2, r: f32, a0: f32, a1: f32) {
        let m = 200;
        for k in 1..m {
            let a = a0 + (a1 - a0) * k as f32 / m as f32;
            pts.push(V2::new(c.x + r * a.cos(), c.y + r * a.sin()));
        }
    }

    /// Two discs of radius `r` joined by a bridge `tw` wide, counter-clockwise.
    fn dumbbell(c1: V2, c2: V2, r: f32, tw: f32) -> Vec<V2> {
        let h = 0.5 * tw;
        let a0 = (h / r).asin();
        let (x0, x1) = (c1.x + r * a0.cos(), c2.x - r * a0.cos());
        let steps = ((x1 - x0) / 0.05).ceil() as usize;
        let mut pts = Vec::new();
        for k in 0..=steps {
            pts.push(V2::new(x0 + (x1 - x0) * k as f32 / steps as f32, c1.y - h));
        }
        arc(&mut pts, c2, r, PI + a0, 3.0 * PI - a0);
        for k in (0..=steps).rev() {
            pts.push(V2::new(x0 + (x1 - x0) * k as f32 / steps as f32, c1.y + h));
        }
        arc(&mut pts, c1, r, a0, TAU - a0);
        pts
    }

    /// Two discs of radius `r` joined by a bridge `tw` wide whose sides swap
    /// over halfway, as the sides of a thread narrower than the outline's
    /// accuracy do: the far disc is wound clockwise.
    fn twisted(c1: V2, c2: V2, r: f32, tw: f32) -> Vec<V2> {
        let h = 0.5 * tw;
        let a0 = (h / r).asin();
        let (x0, x1) = (c1.x + r * a0.cos(), c2.x - r * a0.cos());
        // Odd counts, so neither side has a point where they cross.
        let steps = ((x1 - x0) / 0.05).ceil() as usize | 1;
        let side = |pts: &mut Vec<V2>, steps: usize, from: V2, to: V2| {
            for k in 0..=steps {
                pts.push(from + (to - from) * (k as f32 / steps as f32));
            }
        };
        let mut pts = Vec::new();
        side(&mut pts, steps, V2::new(x0, c1.y - h), V2::new(x1, c1.y + h));
        arc(&mut pts, c2, r, PI - a0, -PI + a0);
        side(&mut pts, steps + 2, V2::new(x1, c1.y - h), V2::new(x0, c1.y + h));
        arc(&mut pts, c1, r, a0, TAU - a0);
        pts
    }

    fn run(pts: Vec<V2>) -> Option<Vec<Contour>> {
        let c = Contour::new(pts);
        let index = EdgeIndex::new(&c.pts);
        pinch(&c, W, &index, &[])
    }

    #[test]
    fn a_fat_film_is_left_alone() {
        let c = Contour::circle(V2::new(10.0, 10.0), 1.0, 0.0015);
        let index = EdgeIndex::new(&c.pts);
        assert!(pinch(&c, W, &index, &[]).is_none());
    }

    #[test]
    fn a_thread_is_cut_off_and_dropped() {
        let pts = tadpole(V2::new(10.0, 10.0), 1.0, 0.001, 5.0);
        let before = signed_area(&pts);
        let pieces = run(pts).expect("the thread should be cut");
        assert_eq!(pieces.len(), 1);
        let p = &pieces[0];
        let a = signed_area(&p.pts);
        assert!(a > 0.0);
        // The thread's own area, 5 cm by 10 um, is gone; the disc stays.
        assert!((before - a - 5.0 * 0.001).abs() < 2e-4, "lost {}", before - a);
        assert!(p.pts.iter().all(|q| q.x < 11.0 + 1e-3), "the thread is still there");
        assert_eq!(p.pts.len(), p.mids.len());
        for (k, m) in p.mids.iter().enumerate() {
            let (a, b) = (p.pts[k], p.pts[(k + 1) % p.pts.len()]);
            assert!(m.dist(a.mid(b)) < 0.01, "midpoint {k} is off its edge");
        }
    }

    #[test]
    fn a_wide_thread_stays() {
        assert!(run(tadpole(V2::new(10.0, 10.0), 1.0, 0.01, 5.0)).is_none());
    }

    #[test]
    fn a_bridge_leaves_two_blobs() {
        let pts = dumbbell(V2::new(10.0, 10.0), V2::new(16.0, 10.0), 1.0, 0.001);
        assert!(signed_area(&pts) > 0.0);
        let pieces = run(pts).expect("the bridge should be cut");
        assert_eq!(pieces.len(), 2, "both blobs survive");
        for p in &pieces {
            let a = signed_area(&p.pts);
            assert!((a - std::f64::consts::PI).abs() < 0.01, "a blob has area {a}");
        }
    }

    #[test]
    fn a_bead_wound_backwards_is_turned_round() {
        let pts = twisted(V2::new(10.0, 10.0), V2::new(16.0, 10.0), 1.0, 0.001);
        assert_eq!(crate::sim::contour::count_crossings(&[pts.as_slice()], 0.05), 1);
        // The shoelace sum cancels the two discs.
        assert!(signed_area(&pts).abs() < 0.01);
        let c = Contour::new(pts);
        let index = EdgeIndex::new(&c.pts);
        // Wound either way round, the film is the disc at its start.
        let pieces = pinch(&c, W, &index, &[]).expect("the crossing should be split");
        assert_eq!(pieces.len(), 2, "both blobs survive");
        let sign = signed_area(&pieces[0].pts).signum();
        for p in &pieces {
            let a = signed_area(&p.pts) * sign;
            assert!((a - std::f64::consts::PI).abs() < 0.01, "a blob has area {a}");
        }
        let refs: Vec<&[V2]> = pieces.iter().map(|p| p.pts.as_slice()).collect();
        assert_eq!(crate::sim::contour::count_crossings(&refs, 0.05), 0);
    }

    #[test]
    fn a_film_running_through_a_crossing_keeps_its_parent_whole() {
        let (c1, c2) = (V2::new(10.0, 10.0), V2::new(16.0, 10.0));
        // The bridge's sides cross where the film inside runs through it:
        // splitting there would split that film as well.
        let mut regions = vec![film(twisted(c1, c2, 1.0, 0.001), NONE, 2.0), film(dumbbell(c1, c2, 0.5, 0.01), 0, 0.5)];
        update_visible_areas(&mut regions, 1e3);
        let before: Vec<usize> = regions.iter().map(|r| r.contour.pts.len()).collect();
        let out = pinch_regions(&mut regions, W);
        assert_eq!((out.cut, out.dropped, out.refused), (0, 0, 1), "{out:?}");
        assert_eq!(regions.iter().map(|r| r.contour.pts.len()).collect::<Vec<_>>(), before);
        assert_eq!(regions[1].parent, 0);
    }

    #[test]
    fn all_thread_disappears() {
        let mut pts = Vec::new();
        for k in 0..=100 {
            pts.push(V2::new(10.0 + 0.05 * k as f32, 10.0));
        }
        for k in (0..=100).rev() {
            pts.push(V2::new(10.0 + 0.05 * k as f32, 10.001));
        }
        let pieces = run(pts).expect("all thread");
        assert!(pieces.is_empty());
    }

    #[test]
    fn clockwise_outlines_work_too() {
        let mut pts = tadpole(V2::new(10.0, 10.0), 1.0, 0.001, 5.0);
        pts.reverse();
        let pieces = run(pts).expect("the thread should be cut");
        assert_eq!(pieces.len(), 1);
        assert!(signed_area(&pieces[0].pts) < 0.0);
    }

    #[test]
    fn cuts_never_touch_a_film_inside() {
        let c = Contour::new(tadpole(V2::new(10.0, 10.0), 1.0, 0.001, 5.0));
        let index = EdgeIndex::new(&c.pts);
        // A tiny film lying across the thread's root.
        let root = c.pts[0];
        let kid = Contour::circle(V2::new(root.x + 0.0002, root.y + 0.0005), 0.0003, 0.00002);
        let lock = OnceLock::new();
        let inside = [Inside { pts: &kid.pts, bbox: Rect::of_points(&kid.pts), index: &lock }];
        // The root cannot be cut, and nowhere else would free the thread.
        assert!(pinch(&c, W, &index, &inside).is_none());
        // Elsewhere along the thread it can.
        let far = Contour::circle(V2::new(root.x + 0.5, root.y + 0.5), 0.0003, 0.00002);
        let lock = OnceLock::new();
        let inside = [Inside { pts: &far.pts, bbox: Rect::of_points(&far.pts), index: &lock }];
        assert_eq!(pinch(&c, W, &index, &inside).map(|p| p.len()), Some(1));
    }

    fn film(pts: Vec<V2>, parent: u32, n: f64) -> Region {
        let paint = Arc::new(Paint::presets()[0].clone());
        let contour = Contour::new(pts);
        let a = signed_area(&contour.pts).abs();
        Region {
            contour,
            film: paint.film(),
            paint,
            volume: 1e-3,
            eos: FilmEos { n, pi_max: 40.0, k: 2.0, a_min: 0.1 },
            tau: 1.0,
            parent,
            area_poly: a,
            area_vis: a,
            s: 0.0,
            awake: true,
            pinched_at: 0,
            young: false,
        }
    }

    #[test]
    fn pieces_keep_pressure_and_films_in_thread_go() {
        let c1 = V2::new(10.0, 10.0);
        let mut regions = vec![
            film(dumbbell(c1, V2::new(16.0, 10.0), 1.0, 0.001), NONE, 2.0),
            // Inside the left blob, and inside the bridge.
            film(Contour::circle(c1, 0.3, 0.001).pts, 0, 0.5),
            film(Contour::circle(V2::new(13.0, 10.0), 0.0003, 0.00002).pts, 0, 0.25),
            // Inside the first child.
            film(Contour::circle(c1, 0.1, 0.001).pts, 1, 0.125),
        ];
        update_visible_areas(&mut regions, 1e3);
        let p0 = regions[0].pressure();
        let (v0, n0) = (regions[0].volume, regions[0].eos.n);
        let total_n: f64 = regions.iter().map(|r| r.eos.n).sum();
        let out = pinch_regions(&mut regions, W);
        assert_eq!((out.cut, out.pieces, out.dropped), (1, 2, 1), "{out:?}");
        update_visible_areas(&mut regions, 1e3);
        assert_eq!(regions.len(), 4);
        // Two blobs, then the film in the left blob, then the one in that.
        assert_eq!(regions.iter().map(|r| r.parent).collect::<Vec<_>>(), [NONE, NONE, 0, 2]);
        assert!(regions[0].contour.bbox.max.x < 12.0 && regions[1].contour.bbox.min.x > 14.0);
        for r in &regions[..2] {
            assert!((r.pressure() - p0).abs() < 1e-3 * p0, "pressure {} vs {p0}", r.pressure());
        }
        let v: f64 = regions[..2].iter().map(|r| r.volume).sum();
        let n: f64 = regions[..2].iter().map(|r| r.eos.n).sum();
        assert!(v < v0 && v > 0.999 * v0 && n < n0);
        let kept: f64 = regions.iter().map(|r| r.eos.n).sum();
        assert!((kept + out.released - total_n).abs() < 1e-9);
        // Checked once; not again until it grows.
        assert_eq!(pinch_regions(&mut regions, W).checked, 0);
    }

    #[test]
    fn a_piece_full_of_films_keeps_some_paint() {
        let (c1, c2) = (V2::new(10.0, 10.0), V2::new(16.0, 10.0));
        let mut regions = vec![film(dumbbell(c1, c2, 1.0, 0.001), NONE, 2.0), film(Contour::circle(c2, 0.99, 0.001).pts, 0, 0.5)];
        update_visible_areas(&mut regions, 1e3);
        // The film inside pokes out of the right blob a little, and covers
        // all of it.
        regions[1].area_poly = 3.2;
        let out = pinch_regions(&mut regions, W);
        assert_eq!((out.cut, out.pieces), (1, 2), "{out:?}");
        update_visible_areas(&mut regions, 1e3);
        for r in &regions[..2] {
            assert!(r.eos.n > 0.0 && r.eos.a_min > 0.0 && r.volume > 0.0, "{:?}", r.eos);
            assert!(r.pressure().is_finite());
        }
    }
}

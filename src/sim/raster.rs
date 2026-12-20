//! Scanline rasterizer that labels every grid cell with the innermost film
//! covering its centre. Contours never cross, so along any row the films
//! containing a point form a nesting chain; the innermost is the one born
//! last, i.e. the largest region index.

use super::geom::V2;
use rayon::prelude::*;

pub const NONE: u32 = u32::MAX;

/// Reusable buffers.
#[derive(Default)]
pub struct RasterScratch {
    rows: Vec<Vec<(f32, u32)>>,
}

const EDGE_CHUNK: usize = 8192;

/// Labels an `nx` by `ny` grid of square cells of size `cell` whose corner is
/// at `origin`. `out[j * nx + i]` receives the index of the innermost contour
/// containing the cell centre, or `NONE`.
pub fn rasterize(contours: &[&[V2]], origin: V2, cell: f32, nx: usize, ny: usize, out: &mut [u32], scratch: &mut RasterScratch) {
    assert_eq!(out.len(), nx * ny);
    // Work items of about EDGE_CHUNK edges each, as runs of
    // (contour, first edge, end edge): a big contour is split, small ones
    // share an item.
    let mut work: Vec<Vec<(u32, usize, usize)>> = Vec::new();
    let mut item = Vec::new();
    let mut size = 0;
    for (ci, c) in contours.iter().enumerate() {
        let n = c.len();
        if n < 3 {
            continue;
        }
        let mut s = 0;
        while s < n {
            let e = (s + EDGE_CHUNK - size).min(n);
            item.push((ci as u32, s, e));
            size += e - s;
            s = e;
            if size == EDGE_CHUNK {
                work.push(std::mem::take(&mut item));
                size = 0;
            }
        }
    }
    if !item.is_empty() {
        work.push(item);
    }
    let inv = 1.0 / cell;
    let parts: Vec<Vec<(u32, f32, u32)>> = work
        .par_iter()
        .map(|runs| {
            let mut v = Vec::new();
            for &(ci, s, e) in runs {
                let pts = contours[ci as usize];
                let n = pts.len();
                for k in s..e {
                    let a = pts[k];
                    let b = pts[(k + 1) % n];
                    if a.y == b.y {
                        continue;
                    }
                    let (lo, hi) = if a.y < b.y { (a.y, b.y) } else { (b.y, a.y) };
                    // Rows whose centre y = origin.y + (j + 0.5) * cell lies in [lo, hi).
                    let j0 = (((lo - origin.y) * inv - 0.5).ceil()).max(0.0) as i64;
                    let j1 = (((hi - origin.y) * inv - 0.5).ceil()).min(ny as f32) as i64;
                    if j1 <= j0 {
                        continue;
                    }
                    let (ax, ay) = (a.x as f64, a.y as f64);
                    let slope = (b.x as f64 - ax) / (b.y as f64 - ay);
                    for j in j0..j1 {
                        let y = origin.y as f64 + (j as f64 + 0.5) * cell as f64;
                        let x = ax + (y - ay) * slope;
                        v.push((j as u32, x as f32, ci));
                    }
                }
            }
            v
        })
        .collect();

    if scratch.rows.len() != ny {
        scratch.rows = vec![Vec::new(); ny];
    }
    for r in scratch.rows.iter_mut() {
        r.clear();
    }
    for part in &parts {
        for &(j, x, ci) in part {
            scratch.rows[j as usize].push((x, ci));
        }
    }
    scratch.rows.par_iter_mut().zip(out.par_chunks_mut(nx)).for_each(|(xs, row)| {
        xs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut active: Vec<u32> = Vec::new();
        let mut i = 0usize;
        for &(x, ci) in xs.iter() {
            let top = active.last().copied().unwrap_or(NONE);
            // Cells whose centre lies left of x.
            let end = (((x - origin.x) * inv - 0.5).ceil()).clamp(0.0, nx as f32) as usize;
            if end > i {
                row[i..end].fill(top);
                i = end;
            }
            match active.binary_search(&ci) {
                Ok(k) => {
                    active.remove(k);
                }
                Err(k) => active.insert(k, ci),
            }
        }
        row[i..].fill(active.last().copied().unwrap_or(NONE));
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::contour::{Contour, contains};

    #[test]
    fn matches_brute_force_on_nested_scene() {
        let mut rng = fastrand::Rng::with_seed(11);
        let mut cs: Vec<Contour> = Vec::new();
        // Nested rings plus scattered, possibly nested, blobs.
        for k in 0..6 {
            cs.push(Contour::circle(V2::new(5.0, 4.0), 3.5 - 0.5 * k as f32, 0.002));
        }
        for _ in 0..30 {
            let c = V2::new(rng.f32() * 10.0, rng.f32() * 8.0);
            let r = 0.2 + rng.f32() * 0.6;
            // Keep the scene non-crossing: only add if disjoint from or
            // strictly inside every existing contour.
            let ok = cs.iter().all(|o| {
                let d = (o.bbox.center() - c).len();
                let ro = o.bbox.width() * 0.5;
                d > ro + r + 0.01 || d + r < ro - 0.01
            });
            if ok {
                // Wobbly blob.
                let n = 200;
                let ph = rng.f32() * 6.0;
                let pts = (0..n)
                    .map(|i| {
                        let a = std::f32::consts::TAU * i as f32 / n as f32;
                        let rr = r * (1.0 + 0.08 * (5.0 * a + ph).sin());
                        V2::new(c.x + rr * a.cos(), c.y + rr * a.sin())
                    })
                    .collect();
                cs.push(Contour::new(pts));
            }
        }
        let refs: Vec<&[V2]> = cs.iter().map(|c| c.pts.as_slice()).collect();
        let (nx, ny, cell) = (200usize, 160usize, 0.05f32);
        let mut out = vec![0u32; nx * ny];
        let mut scratch = RasterScratch::default();
        rasterize(&refs, V2::ZERO, cell, nx, ny, &mut out, &mut scratch);
        let mut mismatches = 0;
        for j in 0..ny {
            for i in 0..nx {
                let p = V2::new((i as f32 + 0.5) * cell, (j as f32 + 0.5) * cell);
                let mut want = NONE;
                for (k, c) in cs.iter().enumerate().rev() {
                    if contains(&c.pts, p) {
                        want = k as u32;
                        break;
                    }
                }
                if out[j * nx + i] != want {
                    mismatches += 1;
                }
            }
        }
        assert_eq!(mismatches, 0);
    }
}

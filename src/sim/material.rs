//! A reference map carried by the bath's surface: for every grid node, the
//! point of "paint texture space" that has flowed there. Pigment grain and
//! pinholes are drawn through it, so they ride and stretch with the films
//! instead of sliding under them.

use super::geom::V2;
use rayon::prelude::*;

#[derive(Clone)]
pub struct MaterialMap {
    /// Nodes across and down; node `(i, j)` sits at `(i h, j h)`.
    pub nx: usize,
    pub ny: usize,
    pub h: f32,
    pub pts: Vec<V2>,
    /// Whether the map is still the identity (nothing has moved yet).
    fresh: bool,
    scratch: Vec<V2>,
}

impl MaterialMap {
    /// A map over `cells_x` by `cells_y` cells of size `h`, at rest.
    pub fn new(cells_x: usize, cells_y: usize, h: f32) -> Self {
        let (nx, ny) = (cells_x + 1, cells_y + 1);
        let mut m = MaterialMap { nx, ny, h, pts: vec![V2::ZERO; nx * ny], fresh: true, scratch: Vec::new() };
        m.reset();
        m
    }

    /// Fresh surface everywhere: texture space is tray space.
    pub fn reset(&mut self) {
        let (nx, h) = (self.nx, self.h);
        for (k, p) in self.pts.iter_mut().enumerate() {
            *p = V2::new((k % nx) as f32 * h, (k / nx) as f32 * h);
        }
        self.fresh = true;
    }

    /// True while texture space is still tray space everywhere.
    pub fn is_fresh(&self) -> bool {
        self.fresh
    }

    /// Takes over another map's points if it has the same shape.
    pub fn set(&mut self, pts: &[V2]) -> bool {
        if pts.len() != self.pts.len() {
            return false;
        }
        self.pts.copy_from_slice(pts);
        self.fresh = false;
        true
    }

    /// Texture point at tray point `p`, bilinear between nodes.
    pub fn sample(&self, p: V2) -> V2 {
        let gx = (p.x / self.h).clamp(0.0, (self.nx - 1) as f32 - 1e-3);
        let gy = (p.y / self.h).clamp(0.0, (self.ny - 1) as f32 - 1e-3);
        let (i, j) = (gx as usize, gy as usize);
        let (fx, fy) = (gx - i as f32, gy - j as f32);
        let k = j * self.nx + i;
        let a = self.pts[k].lerp(self.pts[k + 1], fx);
        let b = self.pts[k + self.nx].lerp(self.pts[k + self.nx + 1], fx);
        a.lerp(b, fy)
    }

    /// Carries the map along the velocity field `vel` for `dt`: each node
    /// takes the texture of the surface that was upstream of it. The way
    /// upstream is traced in RK2 steps of at most half a cell, and at most
    /// `steps` of them (as many as the contours take through the same field):
    /// fast surface near a tine follows the contours closely, still surface
    /// costs one step. The old map is then read once, which keeps it from
    /// blurring.
    ///
    /// `before` and `after` name the film over every node at the start and
    /// the end of the step. A node reads the old map only through nodes of
    /// its own film (see [`MaterialMap::sample_in`]): the texture of the film
    /// outside an edge never bleeds in, which matters most while a drop
    /// opens and its growth would stretch any bleed across the whole film.
    /// Only a node that has just come into its film may reach past the
    /// texture its film's nodes hold; one that was already there reads within
    /// it, so a film's edge in still water cannot feed on itself.
    pub fn advect(&mut self, vel: impl Fn(V2) -> V2 + Sync, dt: f32, steps: u32, before: &[u32], after: &[u32]) {
        assert!(before.len() == self.pts.len() && after.len() == self.pts.len());
        let mut out = std::mem::take(&mut self.scratch);
        out.resize(self.pts.len(), V2::ZERO);
        let (nx, h) = (self.nx, self.h);
        let steps = steps.max(1);
        let me = &*self;
        out.par_chunks_mut(nx).enumerate().for_each(|(j, row)| {
            for (i, o) in row.iter_mut().enumerate() {
                let mut x = V2::new(i as f32 * h, j as f32 * h);
                let mut u1 = vel(x);
                let n = ((u1.len() * dt / (0.5 * h)).ceil() as u32).clamp(1, steps);
                let hdt = dt / n as f32;
                for s in 0..n {
                    if s > 0 {
                        u1 = vel(x);
                    }
                    x -= vel(x - u1 * (0.5 * hdt)) * hdt;
                }
                let k = j * nx + i;
                *o = me.sample_in(x, after[k], before, before[k] != after[k]);
            }
        });
        self.scratch = std::mem::replace(&mut self.pts, out);
        self.fresh = false;
    }

    /// Texture at `p` as film `film` holds it, where `labels` names the film
    /// over every node. Inside a film this is plain bilinear. In a cell that
    /// straddles the film's edge it reads only the film's own nodes: with
    /// three of the four corners, the plane through them; with fewer, a plane
    /// fitted to the film's nodes in the 4 by 4 block around `p`, nearer ones
    /// weighing more. Either way a film's texture gradient carries right up
    /// to its rim. With none of the film's nodes that near it falls back to
    /// plain bilinear.
    ///
    /// Those planes reach past the nodes they are fitted to, so what they
    /// give is held to the range of texture those nodes hold, or that range
    /// widened by its own size each way when `reach` is set. Held to the range, the map can never
    /// leave the texture it holds. A node at the edge of a film in still
    /// water must be held: its plane runs through its own value, a little
    /// past it and back into itself the next step, and the texture there
    /// would grow without end. A node that has just come into a film, at the
    /// rim of an opening drop, is fitted only to the nodes it joins and may
    /// reach.
    pub fn sample_in(&self, p: V2, film: u32, labels: &[u32], reach: bool) -> V2 {
        let (nx, ny) = (self.nx, self.ny);
        let gx = (p.x / self.h).clamp(0.0, (nx - 1) as f32 - 1e-3);
        let gy = (p.y / self.h).clamp(0.0, (ny - 1) as f32 - 1e-3);
        let (i, j) = (gx as usize, gy as usize);
        let (fx, fy) = (gx - i as f32, gy - j as f32);
        let k = j * nx + i;
        let ks = [k, k + 1, k + nx, k + nx + 1];
        let mine = ks.map(|q| labels[q] == film);
        let count = mine.iter().filter(|&&m| m).count();
        if count == 4 {
            return self.sample(p);
        }
        let hold = |t: V2, lo: V2, hi: V2| {
            let m = if reach { hi - lo } else { V2::ZERO };
            t.clamp(lo - m, hi + m)
        };
        if count == 3 {
            // Complete the parallelogram: the missing corner is its two
            // neighbours less the corner across from it.
            let mut t = ks.map(|q| self.pts[q]);
            let miss = mine.iter().position(|&m| !m).unwrap_or(0);
            let (lo, hi) = (t[miss ^ 1].min(t[miss ^ 2]).min(t[miss ^ 3]), t[miss ^ 1].max(t[miss ^ 2]).max(t[miss ^ 3]));
            t[miss] = t[miss ^ 1] + t[miss ^ 2] - t[miss ^ 3];
            return hold(t[0].lerp(t[1], fx).lerp(t[2].lerp(t[3], fx), fy), lo, hi);
        }
        // Weighted least squares for t = a + b dx + c dy about p, in cells,
        // relative to the first node found so large offsets keep precision.
        // In f64: with few nodes the system is nearly singular.
        let (mut s00, mut s01, mut s02, mut s11, mut s12, mut s22) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut r0, mut r1, mut r2) = ([0.0f64; 2], [0.0f64; 2], [0.0f64; 2]);
        let mut base = None;
        let (mut lo, mut hi) = (V2::splat(f32::INFINITY), V2::splat(f32::NEG_INFINITY));
        for jj in j.saturating_sub(1)..=(j + 2).min(ny - 1) {
            let dy = (jj as f32 - gy) as f64;
            for ii in i.saturating_sub(1)..=(i + 2).min(nx - 1) {
                let q = jj * nx + ii;
                if labels[q] != film {
                    continue;
                }
                let v = self.pts[q];
                (lo, hi) = (lo.min(v), hi.max(v));
                let t0 = *base.get_or_insert(v);
                let t = [(v.x - t0.x) as f64, (v.y - t0.y) as f64];
                let dx = (ii as f32 - gx) as f64;
                let w = 1.0 / (0.25 + dx * dx + dy * dy);
                let (wx, wy) = (w * dx, w * dy);
                s00 += w;
                s01 += wx;
                s02 += wy;
                s11 += wx * dx;
                s12 += wx * dy;
                s22 += wy * dy;
                for c in 0..2 {
                    r0[c] += t[c] * w;
                    r1[c] += t[c] * wx;
                    r2[c] += t[c] * wy;
                }
            }
        }
        let Some(t0) = base else {
            return self.sample(p);
        };
        // A little damping on the slopes: nodes in a line (a film one node
        // wide) fix the slope along the line and leave the other one flat.
        let damp = 1e-4 * s00;
        s11 += damp;
        s22 += damp;
        // The intercept is row 0 of the inverse (the matrix is symmetric).
        let c0 = s11 * s22 - s12 * s12;
        let c1 = s12 * s02 - s01 * s22;
        let c2 = s01 * s12 - s11 * s02;
        let det = s00 * c0 + s01 * c1 + s02 * c2;
        let a = |c: usize| if det.abs() <= 1e-12 * s00 * s00 * s00 { r0[c] / s00 } else { (r0[c] * c0 + r1[c] * c1 + r2[c] * c2) / det };
        hold(t0 + V2::new(a(0) as f32, a(1) as f32), lo, hi)
    }

    /// A drop opened a disc of radius `r` at `c`: the surface outside was
    /// pushed out radially (the inverse of the Lu-Jaffer push tells where
    /// each node's surface came from), and the disc holds fresh paint, whose
    /// texture is moved by `fresh` so no two drops share a grain. The fresh
    /// texture is shrunk by `spread`, how much wider the drop will grow: a
    /// spreading film thins its pigment, but the grain it settles into keeps
    /// its size.
    ///
    /// A new drop is barely a cell across, so the fresh texture also covers
    /// every node of every cell the disc touches. Otherwise the cells on its
    /// rim would blend fresh and old texture, and the drop's growth would
    /// stretch that blend over the whole film. The seam lands instead in the
    /// old film just outside, which the drop squeezes into a thin ring.
    pub fn drop(&mut self, c: V2, r: f32, fresh: V2, spread: f32) {
        let mut out = std::mem::take(&mut self.scratch);
        out.resize(self.pts.len(), V2::ZERO);
        let (nx, h) = (self.nx, self.h);
        let r2 = r * r;
        let reach = r + 1.5 * h;
        let reach2 = reach * reach;
        let me = &*self;
        out.par_chunks_mut(nx).enumerate().for_each(|(j, row)| {
            for (i, o) in row.iter_mut().enumerate() {
                let x = V2::new(i as f32 * h, j as f32 * h);
                let d = x - c;
                let d2 = d.x * d.x + d.y * d.y;
                *o = if d2 <= reach2 { c + fresh + d * spread } else { me.sample(c + d * (1.0 - r2 / d2).sqrt()) };
            }
        });
        self.scratch = std::mem::replace(&mut self.pts, out);
        self.fresh = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_drift_shifts_the_texture() {
        let mut m = MaterialMap::new(40, 30, 0.25);
        let same = vec![0; m.pts.len()];
        let u = V2::new(0.5, -0.25);
        for _ in 0..10 {
            m.advect(|_| u, 0.2, 3, &same, &same);
        }
        // Ten steps of 0.2 s: the texture at p came from 2 s upstream.
        let p = V2::new(5.0, 4.0);
        let q = m.sample(p);
        assert!((q - (p - u * 2.0)).len() < 1e-4, "{q:?}");
    }

    #[test]
    fn a_fast_opening_drop_stretches_its_texture_without_folding() {
        // Uniform expansion about c at rate 20/s for 0.1 s: the surface at
        // c + d came from c + d e^-2. One step that long would overshoot.
        let mut m = MaterialMap::new(80, 80, 0.125);
        let c = V2::new(5.0, 5.0);
        let same = vec![0; m.pts.len()];
        m.advect(|p| (p - c) * 20.0, 0.1, 10, &same, &same);
        for d in [V2::new(1.0, 0.0), V2::new(-2.0, 1.5), V2::new(0.3, -3.0)] {
            let want = c + d * (-2.0f32).exp();
            let got = m.sample(c + d);
            assert!((got - want).len() < 0.03 * d.len() * (-2.0f32).exp(), "{d:?}: {got:?} vs {want:?}");
        }
    }

    #[test]
    fn an_opening_film_keeps_its_neighbours_texture_out() {
        // A film of radius 0.15 opens at rate 4/s for 0.5 s, to e^2 times its
        // size, inside a film whose texture lies far off in texture space.
        // Its texture must stay its own right up to its rim; read without
        // regard to films, the rim's blend would spread across it.
        let run = |aware: bool| {
            let mut m = MaterialMap::new(60, 60, 0.1);
            let c = V2::new(3.0, 3.0);
            let shift = V2::new(100.0, 0.0);
            let r0 = 0.15f32;
            for p in m.pts.iter_mut() {
                if p.dist(c) < r0 {
                    *p = c + shift + (*p - c);
                }
            }
            let nodes = m.pts.len();
            let label = |r: f32| -> Vec<u32> {
                (0..nodes).map(|k| u32::from(V2::new((k % 61) as f32 * 0.1, (k / 61) as f32 * 0.1).dist(c) < r)).collect()
            };
            let (s, dt) = (4.0f32, 0.02f32);
            for n in 0..25 {
                let (before, after) = (label(r0 * (s * dt * n as f32).exp()), label(r0 * (s * dt * (n + 1) as f32).exp()));
                if aware {
                    m.advect(|p| (p - c) * s, dt, 2, &before, &after);
                } else {
                    let same = vec![1; nodes];
                    m.advect(|p| (p - c) * s, dt, 2, &same, &same);
                }
            }
            let r = r0 * 2f32.exp();
            let labels = label(r);
            let mut worst = 0.0f32;
            for k in 0..16 {
                let a = k as f32 * std::f32::consts::TAU / 16.0;
                for f in [0.8f32, 0.97] {
                    let d = V2::new(a.cos(), a.sin()) * (f * r);
                    let want = c + shift + d * (-2.0f32).exp();
                    worst = worst.max((m.sample_in(c + d, 1, &labels, true) - want).len() / (d.len() * (-2.0f32).exp()));
                }
            }
            worst
        };
        let aware = run(true);
        assert!(aware < 0.03, "film-aware: {aware}");
        let blind = run(false);
        assert!(blind > 1.0, "the test must exercise the rim: {blind}");
    }

    #[test]
    fn a_drop_pushes_the_texture_outward() {
        let mut m = MaterialMap::new(80, 80, 0.125);
        let c = V2::new(5.0, 5.0);
        let shift = V2::new(100.0, -40.0);
        m.drop(c, 1.0, shift, 3.0);
        // Inside: fresh, shifted and scaled up for the spreading to come.
        // Outside at radius 2: came from radius sqrt(4 - 1).
        assert!((m.sample(V2::new(5.3, 5.2)) - (c + shift + V2::new(0.9, 0.6))).len() < 1e-4);
        let q = m.sample(V2::new(7.0, 5.0));
        assert!((q.x - (5.0 + 3f32.sqrt())).abs() < 2e-2 && (q.y - 5.0).abs() < 1e-4, "{q:?}");
    }

    #[test]
    fn a_film_corner_in_still_water_keeps_its_texture() {
        // The corner of a film that is not moving, with the slow surface
        // running into it, as happens against a wall: the nodes on its edge
        // read a hair outside the film every step. The texture there must
        // stay in the range it starts in; fitting each edge node's plane
        // through its own last value would run it off to infinity.
        let mut m = MaterialMap::new(40, 40, 0.1);
        let mut rng = fastrand::Rng::with_seed(7);
        for p in m.pts.iter_mut() {
            *p += V2::new(rng.f32() - 0.5, rng.f32() - 0.5) * 0.3;
        }
        let (lo, hi) = m.pts.iter().fold((V2::splat(f32::INFINITY), V2::splat(f32::NEG_INFINITY)), |(lo, hi), &p| (lo.min(p), hi.max(p)));
        let labels: Vec<u32> = (0..m.pts.len()).map(|k| u32::from(k % 41 >= 10 && k / 41 >= 10)).collect();
        for _ in 0..3000 {
            m.advect(|_| V2::new(0.004, 0.003), 0.02, 1, &labels, &labels);
        }
        for (k, p) in m.pts.iter().enumerate() {
            assert!(p.x >= lo.x - 1e-4 && p.x <= hi.x + 1e-4 && p.y >= lo.y - 1e-4 && p.y <= hi.y + 1e-4, "node {k}: {p:?}");
        }
    }
}

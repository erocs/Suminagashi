//! Exact flow near young drops.
//!
//! A drop smaller than a few grid cells cannot be represented by the grid's
//! divergence field without turning square. Its spreading is put into the grid
//! as a smooth Gaussian source of the same strength, and contour advection
//! adds the analytic difference between a uniform disc source and that
//! Gaussian. The sum is exact near the drop and, far away, the grid supplies
//! the walls and everything else (a particle-particle / particle-mesh split).

use super::geom::V2;

#[derive(Clone, Copy, Debug)]
pub struct Source {
    pub c: V2,
    /// Area produced per second, cm^2/s.
    pub q: f32,
    /// Radius of the disc the source is spread over, cm.
    pub r: f32,
    /// How far out its correction matters, cm.
    pub reach: f32,
}

pub struct NearField {
    pub sources: Vec<Source>,
    pub sigma: f32,
    tile: f32,
    tw: usize,
    th: usize,
    tiles: Vec<Vec<u32>>,
}

impl NearField {
    pub fn new(width: f32, height: f32, sigma: f32) -> Self {
        let tile = 1.0f32;
        let tw = (width / tile).ceil() as usize + 1;
        let th = (height / tile).ceil() as usize + 1;
        NearField { sources: Vec::new(), sigma, tile, tw, th, tiles: vec![Vec::new(); tw * th] }
    }

    /// A source of strength `q` spread over a disc of radius `r` at `c`,
    /// its correction left out wherever it is slower than `eps` (cm/s);
    /// `None` if it is that slow everywhere.
    pub fn source(&self, c: V2, q: f32, r: f32, eps: f32) -> Option<Source> {
        if q.abs() <= eps * std::f32::consts::TAU * r.min(self.sigma).max(1e-4) {
            return None;
        }
        // Outside the disc the correction is q/(2 pi d) exp(-d^2 / 2 sigma^2),
        // no faster than at the rim times the exponential.
        let rim = q.abs() / (std::f32::consts::TAU * r);
        let tail = self.sigma * (2.0 * (rim / eps).max(1.0).ln()).sqrt();
        Some(Source { c, q, r, reach: r.max(tail) })
    }

    pub fn set(&mut self, sources: Vec<Source>) {
        for t in self.tiles.iter_mut() {
            t.clear();
        }
        self.sources = sources;
        for (k, s) in self.sources.iter().enumerate() {
            let reach = s.reach;
            let x0 = ((s.c.x - reach) / self.tile).floor().max(0.0) as usize;
            let x1 = (((s.c.x + reach) / self.tile).floor() as usize).min(self.tw - 1);
            let y0 = ((s.c.y - reach) / self.tile).floor().max(0.0) as usize;
            let y1 = (((s.c.y + reach) / self.tile).floor() as usize).min(self.th - 1);
            for ty in y0..=y1 {
                for tx in x0..=x1 {
                    self.tiles[ty * self.tw + tx].push(k as u32);
                }
            }
        }
    }

    /// Velocity to add to the grid's velocity at `p`.
    #[inline]
    pub fn correction(&self, p: V2) -> V2 {
        if self.sources.is_empty() {
            return V2::ZERO;
        }
        let tx = ((p.x / self.tile).max(0.0) as usize).min(self.tw - 1);
        let ty = ((p.y / self.tile).max(0.0) as usize).min(self.th - 1);
        let mut out = V2::ZERO;
        let two_s2 = 2.0 * self.sigma * self.sigma;
        for &k in &self.tiles[ty * self.tw + tx] {
            let s = &self.sources[k as usize];
            let d = p - s.c;
            let r2 = d.len2();
            let reach = s.reach;
            if r2 >= reach * reach || r2 < 1e-14 {
                continue;
            }
            let r = r2.sqrt();
            let k2pi = s.q / std::f32::consts::TAU;
            let disc = if r < s.r { k2pi * r / (s.r * s.r) } else { k2pi / r };
            let blob = k2pi / r * (1.0 - (-r2 / two_s2).exp());
            out += d * ((disc - blob) / r);
        }
        out
    }

    /// Upper bound on the velocity gradient the correction adds, 1/s.
    pub fn max_gradient(&self) -> f32 {
        let s2 = self.sigma * self.sigma;
        self.sources.iter().map(|s| s.q.abs() / std::f32::consts::TAU * (1.0 / (s.r * s.r).max(1e-6) + 0.5 / s2)).fold(0.0, f32::max)
    }

    /// Upper bound on the correction's speed, cm/s.
    pub fn max_speed(&self) -> f32 {
        self.sources.iter().map(|s| s.q.abs() / (std::f32::consts::TAU * s.r.min(self.sigma).max(1e-4))).fold(0.0, f32::max)
    }

    /// Whether any source's correction reaches the rectangle.
    pub fn touches(&self, min: V2, max: V2) -> bool {
        if self.sources.is_empty() {
            return false;
        }
        let tx = |x: f32| ((x / self.tile).max(0.0) as usize).min(self.tw - 1);
        let ty = |y: f32| ((y / self.tile).max(0.0) as usize).min(self.th - 1);
        (ty(min.y)..=ty(max.y)).any(|y| {
            (tx(min.x)..=tx(max.x)).any(|x| {
                self.tiles[y * self.tw + x].iter().any(|&k| {
                    let s = &self.sources[k as usize];
                    let reach = s.reach;
                    s.c.x + reach >= min.x && s.c.x - reach <= max.x && s.c.y + reach >= min.y && s.c.y - reach <= max.y
                })
            })
        })
    }

    /// Adds each source to a cell-centred divergence grid as a normalised
    /// Gaussian blob (so the grid integral equals `q` exactly).
    pub fn splat(&self, s_grid: &mut [f32], nx: usize, ny: usize, h: f32) {
        let two_s2 = 2.0 * self.sigma * self.sigma;
        let reach = 4.0 * self.sigma;
        let mut weights: Vec<(usize, f32)> = Vec::new();
        for s in &self.sources {
            weights.clear();
            let i0 = ((s.c.x - reach) / h).floor().max(0.0) as usize;
            let i1 = (((s.c.x + reach) / h).ceil() as usize).min(nx - 1);
            let j0 = ((s.c.y - reach) / h).floor().max(0.0) as usize;
            let j1 = (((s.c.y + reach) / h).ceil() as usize).min(ny - 1);
            let mut sum = 0.0f32;
            for j in j0..=j1 {
                for i in i0..=i1 {
                    let p = V2::new((i as f32 + 0.5) * h, (j as f32 + 0.5) * h);
                    let w = (-p.dist2(s.c) / two_s2).exp();
                    if w > 1e-4 {
                        weights.push((j * nx + i, w));
                        sum += w;
                    }
                }
            }
            if sum <= 0.0 {
                continue;
            }
            let scale = s.q / (sum * h * h);
            for &(k, w) in &weights {
                s_grid[k] += w * scale;
            }
        }
    }
}

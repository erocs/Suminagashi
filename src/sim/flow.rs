//! Surface flow of the bath on a staggered (MAC) grid.
//!
//! The velocity is the sum of:
//! * momentum from tools, breath and drafts, carried by inertia (water) or
//!   damped almost at once (viscous size), and
//! * the dilatation of the floating films, imposed exactly through the
//!   projection's target divergence `s(x)`. That part has no memory: when the
//!   film pressures balance, `s` is zero and the spreading stops.
//!
//! Per step: semi-Lagrangian advection, forces, tine penalization, implicit
//! viscosity plus bottom drag (red-black Gauss-Seidel when a few sweeps
//! converge, otherwise an exact spectral solve), then projection to the target
//! divergence with the exact DCT Poisson solver.

use super::geom::V2;
use super::poisson::{Poisson, Spectral, Wall};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct FlowParams {
    /// Surface kinematic viscosity, cm^2/s. Sets the width of a tine's wake.
    pub nu: f32,
    /// Bottom drag, 1/s. Sets how quickly motion stops.
    pub beta: f32,
    /// Carry momentum along the flow (matters on plain water).
    pub advect: bool,
}

/// A stylus or comb tooth moving through the surface.
#[derive(Clone, Copy, Debug)]
pub struct Tine {
    pub pos: V2,
    pub vel: V2,
    pub radius: f32,
}

/// Gauss-Seidel sweeps stop once the slowest error mode has shrunk this much.
const DIFFUSE_TOL: f32 = 3e-3;
/// Above this many sweeps the exact spectral solve is cheaper.
const GS_MAX: usize = 8;
/// Sweeps after a spectral solve that re-impose the tines inside the solve.
const PENAL_SWEEPS: usize = 2;

/// What one pass over the field learns: the largest velocity-gradient
/// component (1/s), which bounds how far apart a step can pull neighbouring
/// points; the largest face speed; and the largest face speed in each
/// `tile` x `tile` block of cells (row-major, `nx.div_ceil(tile)` wide).
pub struct Survey {
    pub grad: f32,
    pub speed: f32,
    pub tiles: Vec<f32>,
}

pub struct FlowGrid {
    pub nx: usize,
    pub ny: usize,
    pub h: f32,
    ih: f32,
    /// u faces: `ny` rows of `nx + 1`, at (i h, (j + 1/2) h).
    pub u: Vec<f32>,
    /// v faces: `ny + 1` rows of `nx`, at ((i + 1/2) h, j h).
    pub v: Vec<f32>,
    u_rhs: Vec<f32>,
    v_rhs: Vec<f32>,
    wu: Vec<f32>,
    tu: Vec<f32>,
    wv: Vec<f32>,
    tv: Vec<f32>,
    penal_active: bool,
    div: Vec<f32>,
    p: Vec<f32>,
    poisson: Poisson,
    /// Exact diffusion of interior u faces (walls in x hold u = 0) and
    /// interior v faces, with their buffers.
    spec_u: Spectral,
    spec_v: Spectral,
    su: Vec<f32>,
    sv: Vec<f32>,
}

#[derive(Clone, Copy)]
struct SharedMut(*mut f32);
// SAFETY: used only for red-black sweeps where concurrent writers touch
// disjoint indices and never read an index another thread writes in the same
// half-sweep.
unsafe impl Send for SharedMut {}
unsafe impl Sync for SharedMut {}

impl FlowGrid {
    pub fn new(nx: usize, ny: usize, h: f32) -> Self {
        let nu = (nx + 1) * ny;
        let nv = nx * (ny + 1);
        FlowGrid {
            nx,
            ny,
            h,
            ih: 1.0 / h,
            u: vec![0.0; nu],
            v: vec![0.0; nv],
            u_rhs: vec![0.0; nu],
            v_rhs: vec![0.0; nv],
            wu: vec![0.0; nu],
            tu: vec![0.0; nu],
            wv: vec![0.0; nv],
            tv: vec![0.0; nv],
            penal_active: false,
            div: vec![0.0; nx * ny],
            p: vec![0.0; nx * ny],
            poisson: Poisson::new(nx, ny, h),
            spec_u: Spectral::new(nx - 1, ny, Wall::Dirichlet, Wall::Neumann),
            spec_v: Spectral::new(nx, ny - 1, Wall::Neumann, Wall::Dirichlet),
            su: vec![0.0; (nx - 1) * ny],
            sv: vec![0.0; nx * (ny - 1)],
        }
    }

    pub fn clear(&mut self) {
        self.u.fill(0.0);
        self.v.fill(0.0);
        self.p.fill(0.0);
    }

    #[inline]
    fn sample_u(&self, x: f32, y: f32) -> f32 {
        let nxu = self.nx + 1;
        let fx = (x * self.ih).clamp(0.0, self.nx as f32);
        let fy = (y * self.ih - 0.5).clamp(0.0, (self.ny - 1) as f32);
        let i0 = (fx as usize).min(self.nx - 1);
        let j0 = (fy as usize).min(self.ny.saturating_sub(2));
        let tx = fx - i0 as f32;
        let ty = (fy - j0 as f32).min(1.0);
        let r0 = j0 * nxu + i0;
        let r1 = (j0 + 1).min(self.ny - 1) * nxu + i0;
        debug_assert!(r1 + 1 < self.u.len());
        // SAFETY: the clamps above keep i0 + 1 <= nx and both rows < ny
        // (a NaN coordinate casts to 0).
        let (a0, a1, b0, b1) =
            unsafe { (*self.u.get_unchecked(r0), *self.u.get_unchecked(r0 + 1), *self.u.get_unchecked(r1), *self.u.get_unchecked(r1 + 1)) };
        let a = a0 + (a1 - a0) * tx;
        let b = b0 + (b1 - b0) * tx;
        a + (b - a) * ty
    }

    #[inline]
    fn sample_v(&self, x: f32, y: f32) -> f32 {
        let nx = self.nx;
        let fx = (x * self.ih - 0.5).clamp(0.0, (self.nx - 1) as f32);
        let fy = (y * self.ih).clamp(0.0, self.ny as f32);
        let i0 = (fx as usize).min(self.nx.saturating_sub(2));
        let j0 = (fy as usize).min(self.ny - 1);
        let tx = (fx - i0 as f32).min(1.0);
        let ty = fy - j0 as f32;
        let i1 = (i0 + 1).min(nx - 1);
        let (r0, r1) = (j0 * nx, (j0 + 1) * nx);
        debug_assert!(r1 + i1 < self.v.len());
        // SAFETY: the clamps above keep i0, i1 < nx and j0 + 1 <= ny (a NaN
        // coordinate casts to 0).
        let (a0, a1, b0, b1) = unsafe {
            (*self.v.get_unchecked(r0 + i0), *self.v.get_unchecked(r0 + i1), *self.v.get_unchecked(r1 + i0), *self.v.get_unchecked(r1 + i1))
        };
        let a = a0 + (a1 - a0) * tx;
        let b = b0 + (b1 - b0) * tx;
        a + (b - a) * ty
    }

    /// Bilinear velocity at a point (cm/s).
    #[inline]
    pub fn sample(&self, p: V2) -> V2 {
        V2::new(self.sample_u(p.x, p.y), self.sample_v(p.x, p.y))
    }

    pub fn max_speed(&self) -> f32 {
        let mu = self.u.par_iter().fold(|| 0.0f32, |m, &x| m.max(x.abs())).reduce(|| 0.0, f32::max);
        let mv = self.v.par_iter().fold(|| 0.0f32, |m, &x| m.max(x.abs())).reduce(|| 0.0, f32::max);
        mu.max(mv)
    }

    pub fn survey(&self, tile: usize) -> Survey {
        let (nx, ny) = (self.nx, self.ny);
        let nxu = nx + 1;
        let tw = nx.div_ceil(tile);
        let mut tiles = vec![0.0f32; tw * ny.div_ceil(tile)];
        let (u, v) = (&self.u, &self.v);
        let grad = tiles
            .par_chunks_mut(tw)
            .enumerate()
            .map(|(ty, row)| {
                let mut g = 0.0f32;
                for j in ty * tile..((ty + 1) * tile).min(ny) {
                    for i in 0..nx {
                        let (ul, ur) = (u[j * nxu + i], u[j * nxu + i + 1]);
                        let (vb, vt) = (v[j * nx + i], v[(j + 1) * nx + i]);
                        let m = ul.abs().max(ur.abs()).max(vb.abs()).max(vt.abs());
                        let t = &mut row[i / tile];
                        *t = t.max(m);
                        g = g.max((ur - ul).abs()).max((vt - vb).abs());
                        if j + 1 < ny {
                            g = g.max((u[(j + 1) * nxu + i] - ul).abs());
                        }
                        if i + 1 < nx {
                            g = g.max((v[j * nx + i + 1] - vb).abs());
                        }
                    }
                }
                g
            })
            .reduce(|| 0.0, f32::max)
            * self.ih;
        let speed = tiles.iter().copied().fold(0.0, f32::max);
        Survey { grad, speed, tiles }
    }

    /// Divergence of the current field per cell (1/s).
    pub fn divergence(&self, out: &mut [f32]) {
        let (nx, h) = (self.nx, self.h);
        let nxu = nx + 1;
        out.par_chunks_mut(nx).enumerate().for_each(|(j, row)| {
            for (i, d) in row.iter_mut().enumerate() {
                *d = (self.u[j * nxu + i + 1] - self.u[j * nxu + i] + self.v[(j + 1) * nx + i] - self.v[j * nx + i]) / h;
            }
        });
    }

    fn enforce_walls(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        let nxu = nx + 1;
        for j in 0..ny {
            self.u[j * nxu] = 0.0;
            self.u[j * nxu + nx] = 0.0;
        }
        for i in 0..nx {
            self.v[i] = 0.0;
            self.v[ny * nx + i] = 0.0;
        }
    }

    fn advect(&mut self, dt: f32) {
        let (nx, ny, h) = (self.nx, self.ny, self.h);
        let nxu = nx + 1;
        let w = nx as f32 * h;
        let ht = ny as f32 * h;
        let mut nu = std::mem::take(&mut self.u_rhs);
        let mut nv = std::mem::take(&mut self.v_rhs);
        {
            let me = &*self;
            let (u, v) = (&me.u, &me.v);
            // Midpoint backtrace. The velocity at the face itself is exact:
            // its own component plus the mean of the four nearest others.
            nu.par_chunks_mut(nxu).enumerate().for_each(|(j, row)| {
                let y = (j as f32 + 0.5) * h;
                let (vb, vt) = (&v[j * nx..(j + 1) * nx], &v[(j + 1) * nx..(j + 2) * nx]);
                let ur = &u[j * nxu..(j + 1) * nxu];
                for (i, out) in row.iter_mut().enumerate() {
                    let (il, ir) = (i.saturating_sub(1), i.min(nx - 1));
                    let vel = V2::new(ur[i], 0.25 * (vb[il] + vb[ir] + vt[il] + vt[ir]));
                    let p = V2::new(i as f32 * h, y);
                    let vm = me.sample(p - vel * (0.5 * dt));
                    let b = p - vm * dt;
                    *out = me.sample_u(b.x.clamp(0.0, w), b.y.clamp(0.0, ht));
                }
            });
            nv.par_chunks_mut(nx).enumerate().for_each(|(j, row)| {
                let y = j as f32 * h;
                let (jl, jr) = (j.saturating_sub(1), j.min(ny - 1));
                let (ub, ut) = (&u[jl * nxu..(jl + 1) * nxu], &u[jr * nxu..(jr + 1) * nxu]);
                let vr = &v[j * nx..(j + 1) * nx];
                for (i, out) in row.iter_mut().enumerate() {
                    let vel = V2::new(0.25 * (ub[i] + ub[i + 1] + ut[i] + ut[i + 1]), vr[i]);
                    let p = V2::new((i as f32 + 0.5) * h, y);
                    let vm = me.sample(p - vel * (0.5 * dt));
                    let b = p - vm * dt;
                    *out = me.sample_v(b.x.clamp(0.0, w), b.y.clamp(0.0, ht));
                }
            });
        }
        self.u_rhs = std::mem::replace(&mut self.u, nu);
        self.v_rhs = std::mem::replace(&mut self.v, nv);
    }

    fn apply_force(&mut self, dt: f32, force: &(dyn Fn(V2) -> V2 + Sync)) {
        let (nx, h) = (self.nx, self.h);
        let nxu = nx + 1;
        self.u.par_chunks_mut(nxu).enumerate().for_each(|(j, row)| {
            for (i, u) in row.iter_mut().enumerate() {
                *u += dt * force(V2::new(i as f32 * h, (j as f32 + 0.5) * h)).x;
            }
        });
        self.v.par_chunks_mut(nx).enumerate().for_each(|(j, row)| {
            for (i, v) in row.iter_mut().enumerate() {
                *v += dt * force(V2::new((i as f32 + 0.5) * h, j as f32 * h)).y;
            }
        });
    }

    fn build_penalization(&mut self, tines: &[Tine]) {
        if self.penal_active {
            self.wu.fill(0.0);
            self.wv.fill(0.0);
        }
        self.penal_active = !tines.is_empty();
        let (nx, ny, h) = (self.nx, self.ny, self.h);
        let nxu = nx + 1;
        let fall = 1.5 * h;
        for t in tines {
            let reach = t.radius + fall;
            let weight = |p: V2| -> f32 {
                let d = p.dist(t.pos);
                if d <= t.radius { 1.0 } else { (1.0 - (d - t.radius) / fall).max(0.0) }
            };
            // u faces
            let i0 = ((t.pos.x - reach) / h).floor().max(1.0) as usize;
            let i1 = (((t.pos.x + reach) / h).ceil() as usize).min(nx - 1);
            let j0 = ((t.pos.y - reach) / h - 0.5).floor().max(0.0) as usize;
            let j1 = (((t.pos.y + reach) / h - 0.5).ceil().max(0.0) as usize).min(ny - 1);
            for j in j0..=j1 {
                for i in i0..=i1 {
                    let w = weight(V2::new(i as f32 * h, (j as f32 + 0.5) * h));
                    let k = j * nxu + i;
                    if w > self.wu[k] {
                        self.wu[k] = w;
                        self.tu[k] = t.vel.x;
                    }
                }
            }
            // v faces
            let i0 = ((t.pos.x - reach) / h - 0.5).floor().max(0.0) as usize;
            let i1 = (((t.pos.x + reach) / h - 0.5).ceil().max(0.0) as usize).min(nx - 1);
            let j0 = ((t.pos.y - reach) / h).floor().max(1.0) as usize;
            let j1 = (((t.pos.y + reach) / h).ceil() as usize).min(ny - 1);
            for j in j0..=j1 {
                for i in i0..=i1 {
                    let w = weight(V2::new((i as f32 + 0.5) * h, j as f32 * h));
                    let k = j * nx + i;
                    if w > self.wv[k] {
                        self.wv[k] = w;
                        self.tv[k] = t.vel.y;
                    }
                }
            }
        }
    }

    fn apply_penalization(&mut self) {
        if !self.penal_active {
            return;
        }
        for ((u, &w), &t) in self.u.iter_mut().zip(&self.wu).zip(&self.tu) {
            if w > 0.0 {
                *u += w * (t - *u);
            }
        }
        for ((v, &w), &t) in self.v.iter_mut().zip(&self.wv).zip(&self.tv) {
            if w > 0.0 {
                *v += w * (t - *v);
            }
        }
    }

    /// Implicit `(1 + beta dt) u - nu dt lap(u) = u` with free-slip
    /// tangential walls, holding penalized faces toward their tine velocity.
    fn diffuse(&mut self, dt: f32, params: &FlowParams) {
        let a = params.nu * dt / (self.h * self.h);
        let diag0 = 1.0 + params.beta * dt;
        if a < 1e-6 {
            let s = 1.0 / diag0;
            self.u.iter_mut().for_each(|u| *u *= s);
            self.v.iter_mut().for_each(|v| *v *= s);
            self.apply_penalization();
            return;
        }
        self.u_rhs.copy_from_slice(&self.u);
        self.v_rhs.copy_from_slice(&self.v);
        // Starting from the right-hand side, the slowest error mode is the
        // smoothest, and each red-black sweep shrinks it by r^2.
        let r = 4.0 * a / (diag0 + 4.0 * a);
        let sweeps = ((DIFFUSE_TOL.ln() / (2.0 * r.ln())).ceil() as usize).max(2);
        if sweeps <= GS_MAX {
            self.gauss_seidel(sweeps, a, diag0);
            return;
        }
        let (nx, ny) = (self.nx, self.ny);
        let nxu = nx + 1;
        let mut su = std::mem::take(&mut self.su);
        su.par_chunks_mut(nx - 1).zip(self.u.par_chunks(nxu)).for_each(|(s, row)| s.copy_from_slice(&row[1..nx]));
        self.spec_u.solve(&mut su, diag0, a);
        self.u.par_chunks_mut(nxu).zip(su.par_chunks(nx - 1)).for_each(|(row, s)| row[1..nx].copy_from_slice(s));
        self.su = su;
        let mut sv = std::mem::take(&mut self.sv);
        sv.copy_from_slice(&self.v[nx..ny * nx]);
        self.spec_v.solve(&mut sv, diag0, a);
        self.v[nx..ny * nx].copy_from_slice(&sv);
        self.sv = sv;
        if self.penal_active {
            self.gauss_seidel(PENAL_SWEEPS, a, diag0);
        }
    }

    /// Red-black Gauss-Seidel sweeps of the diffusion system for both
    /// components at once (they do not couple), right-hand side in `*_rhs`.
    fn gauss_seidel(&mut self, sweeps: usize, a: f32, diag0: f32) {
        let (nx, ny) = (self.nx, self.ny);
        let nxu = nx + 1;
        let penal = self.penal_active;
        let up = SharedMut(self.u.as_mut_ptr());
        let vp = SharedMut(self.v.as_mut_ptr());
        let (urhs, vrhs) = (&self.u_rhs, &self.v_rhs);
        let (wu, tu, wv, tv) = (&self.wu, &self.tu, &self.wv, &self.tv);
        for _ in 0..sweeps {
            for color in 0..2usize {
                (0..ny).into_par_iter().with_min_len(8).for_each(|j| {
                    let (up, vp) = (up, vp);
                    // u faces: interior columns 1..nx, rows 0..ny.
                    let mut i = 1 + (color + j + 1) % 2;
                    while i < nx {
                        let k = j * nxu + i;
                        // SAFETY: k has parity `color`; neighbours have the
                        // other parity and no thread writes them this half-sweep.
                        unsafe {
                            let p = up.0;
                            let mut s = *p.add(k - 1) + *p.add(k + 1);
                            let mut cnt = 2.0;
                            if j > 0 {
                                s += *p.add(k - nxu);
                                cnt += 1.0;
                            }
                            if j + 1 < ny {
                                s += *p.add(k + nxu);
                                cnt += 1.0;
                            }
                            let mut val = (urhs[k] + a * s) / (diag0 + a * cnt);
                            if penal && wu[k] > 0.0 {
                                val += wu[k] * (tu[k] - val);
                            }
                            *p.add(k) = val;
                        }
                        i += 2;
                    }
                    // v faces: columns 0..nx, interior rows 1..ny.
                    if j == 0 {
                        return;
                    }
                    let mut i = (color + j) % 2;
                    while i < nx {
                        let k = j * nx + i;
                        // SAFETY: as above, red-black parity on (i + j).
                        unsafe {
                            let p = vp.0;
                            let mut s = *p.add(k - nx) + *p.add(k + nx);
                            let mut cnt = 2.0;
                            if i > 0 {
                                s += *p.add(k - 1);
                                cnt += 1.0;
                            }
                            if i + 1 < nx {
                                s += *p.add(k + 1);
                                cnt += 1.0;
                            }
                            let mut val = (vrhs[k] + a * s) / (diag0 + a * cnt);
                            if penal && wv[k] > 0.0 {
                                val += wv[k] * (tv[k] - val);
                            }
                            *p.add(k) = val;
                        }
                        i += 2;
                    }
                });
            }
        }
    }

    /// Makes `div(u) = s` exactly (up to the mean of `s`, which Neumann walls
    /// cannot admit).
    pub fn project(&mut self, s: &[f32]) {
        let (nx, ny, h) = (self.nx, self.ny, self.h);
        let nxu = nx + 1;
        let mut div = std::mem::take(&mut self.div);
        self.divergence(&mut div);
        div.par_iter_mut().zip(s.par_iter()).for_each(|(d, &t)| *d -= t);
        let mut p = std::mem::take(&mut self.p);
        self.poisson.solve(&div, &mut p);
        let ih = 1.0 / h;
        self.u.par_chunks_mut(nxu).enumerate().for_each(|(j, row)| {
            for i in 1..nx {
                row[i] -= (p[j * nx + i] - p[j * nx + i - 1]) * ih;
            }
        });
        self.v.par_chunks_mut(nx).enumerate().skip(1).take(ny - 1).for_each(|(j, row)| {
            for (i, v) in row.iter_mut().enumerate() {
                *v -= (p[j * nx + i] - p[(j - 1) * nx + i]) * ih;
            }
        });
        self.div = div;
        self.p = p;
    }

    /// One full step of the bath surface.
    pub fn step(&mut self, dt: f32, params: &FlowParams, tines: &[Tine], force: Option<&(dyn Fn(V2) -> V2 + Sync)>, s: &[f32]) {
        if params.advect {
            self.advect(dt);
        }
        if let Some(f) = force {
            self.apply_force(dt, f);
        }
        self.build_penalization(tines);
        self.apply_penalization();
        self.enforce_walls();
        self.diffuse(dt, params);
        self.enforce_walls();
        self.project(s);
        if self.penal_active {
            self.apply_penalization();
            self.enforce_walls();
            self.project(s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_hits_target_divergence() {
        let (nx, ny, h) = (48usize, 32usize, 0.1f32);
        let mut g = FlowGrid::new(nx, ny, h);
        let mut rng = fastrand::Rng::with_seed(3);
        g.u.iter_mut().for_each(|u| *u = rng.f32() - 0.5);
        g.v.iter_mut().for_each(|v| *v = rng.f32() - 0.5);
        g.enforce_walls();
        let mut s = vec![0.0f32; nx * ny];
        // A source blob and a matching uniform sink elsewhere.
        for j in 10..14 {
            for i in 10..14 {
                s[j * nx + i] = 3.0;
            }
        }
        let mean = s.iter().sum::<f32>() / s.len() as f32;
        s.iter_mut().for_each(|x| *x -= mean);
        g.project(&s);
        let mut d = vec![0.0; nx * ny];
        g.divergence(&mut d);
        let err = d.iter().zip(&s).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 2e-3, "divergence error {err}");
    }

    #[test]
    fn drag_stops_motion() {
        let (nx, ny, h) = (32usize, 32usize, 0.1f32);
        let mut g = FlowGrid::new(nx, ny, h);
        g.u.iter_mut().for_each(|u| *u = 1.0);
        g.enforce_walls();
        let s = vec![0.0; nx * ny];
        let p = FlowParams { nu: 2.0, beta: 8.0, advect: false };
        for _ in 0..60 {
            g.step(1.0 / 60.0, &p, &[], None, &s);
        }
        assert!(g.max_speed() < 1e-2, "speed {}", g.max_speed());
    }

    #[test]
    fn tine_drags_fluid() {
        // After the viscous wake has developed, fluid beside a moving tine is
        // dragged along with it, and the effect decays with distance.
        let (nx, ny, h) = (96usize, 64usize, 0.1f32);
        let mut g = FlowGrid::new(nx, ny, h);
        let s = vec![0.0; nx * ny];
        let p = FlowParams { nu: 1.0, beta: 5.0, advect: false };
        let dt = 0.005;
        let mut pos = V2::new(2.0, 3.2);
        let vel = V2::new(10.0, 0.0);
        for _ in 0..100 {
            let t = Tine { pos, vel, radius: 0.08 };
            g.step(dt, &p, &[t], None, &s);
            pos += vel * dt;
        }
        let at = g.sample(pos);
        let near = g.sample(pos + V2::new(-0.2, 0.3));
        let far = g.sample(pos + V2::new(-0.2, 2.5));
        assert!(at.x > 5.0, "at tine {at:?}");
        assert!(near.x > 0.3 && near.x < at.x, "near {near:?}");
        assert!(far.x.abs() < near.x, "far {far:?}");
    }

    #[test]
    #[ignore]
    fn bench_stages() {
        let (nx, ny) = (512usize, 360usize);
        let h = 50.0 / nx as f32;
        let mut g = FlowGrid::new(nx, ny, h);
        let s = vec![0.0; nx * ny];
        let p = FlowParams { nu: 0.6, beta: 2.5, advect: true };
        let dt = 1.0 / 300.0;
        let mut pos = V2::new(10.0, 10.0);
        let vel = V2::new(16.0, 0.0);
        for _ in 0..20 {
            g.step(dt, &p, &[Tine { pos, vel, radius: 0.1 }], None, &s);
            pos += vel * dt;
        }
        let n = 50;
        let time = |name: &str, f: &mut dyn FnMut()| {
            let t = std::time::Instant::now();
            for _ in 0..n {
                f();
            }
            eprintln!("{name}: {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / n as f64);
        };
        time("advect", &mut || g.advect(dt));
        time("penalize", &mut || {
            g.build_penalization(&[Tine { pos, vel, radius: 0.1 }]);
            g.apply_penalization();
        });
        time("diffuse", &mut || g.diffuse(dt, &p));
        time("project", &mut || g.project(&s));
        time("survey", &mut || {
            std::hint::black_box(g.survey(16));
        });
        for (name, dt) in [("diffuse 1/96", 1.0 / 96.0), ("diffuse 1/30", 1.0 / 30.0)] {
            time(name, &mut || g.diffuse(dt, &p));
        }
        time("step", &mut || g.step(dt, &p, &[Tine { pos, vel, radius: 0.1 }], None, &s));
    }
}

//! Exact solves of constant-coefficient screened Poisson problems
//! `(d0 - a h^2 lap) x = rhs` on rectangular grids. Each axis has either
//! zero-flux (Neumann) walls between cell centres, diagonalised by the DCT-II,
//! or zero-value (Dirichlet) walls one spacing beyond the first and last
//! sample, diagonalised by the DST-I. One forward and one inverse 2D transform
//! solve it directly, whatever `a` is.

use rayon::prelude::*;
use rustdct::{DctPlanner, Dst1, TransformType2And3};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wall {
    Neumann,
    Dirichlet,
}

enum Axis {
    Cos(Arc<dyn TransformType2And3<f32>>),
    Sin(Arc<dyn Dst1<f32>>),
}

impl Axis {
    fn plan(planner: &mut DctPlanner<f32>, wall: Wall, n: usize) -> Self {
        match wall {
            Wall::Neumann => Axis::Cos(planner.plan_dct2(n)),
            Wall::Dirichlet => Axis::Sin(planner.plan_dst1(n)),
        }
    }

    fn scratch_len(&self) -> usize {
        match self {
            Axis::Cos(t) => t.get_scratch_len(),
            Axis::Sin(t) => t.get_scratch_len(),
        }
    }

    fn forward(&self, row: &mut [f32], scratch: &mut [f32]) {
        match self {
            Axis::Cos(t) => t.process_dct2_with_scratch(row, scratch),
            Axis::Sin(t) => t.process_dst1_with_scratch(row, scratch),
        }
    }

    /// Inverse of `forward` up to the factor `norm`.
    fn inverse(&self, row: &mut [f32], scratch: &mut [f32]) {
        match self {
            Axis::Cos(t) => t.process_dct3_with_scratch(row, scratch),
            Axis::Sin(t) => t.process_dst1_with_scratch(row, scratch),
        }
    }

    /// `inverse(forward(x)) = x / norm`.
    fn norm(&self, n: usize) -> f64 {
        match self {
            Axis::Cos(_) => 2.0 / n as f64,
            Axis::Sin(_) => 2.0 / (n + 1) as f64,
        }
    }

    /// `s_k` with the 1D Laplacian's eigenvalues `-4 s_k / h^2`.
    fn sin2(&self, n: usize) -> Vec<f32> {
        let pi = std::f64::consts::PI;
        (0..n)
            .map(|k| {
                let th = match self {
                    Axis::Cos(_) => pi * k as f64 / (2.0 * n as f64),
                    Axis::Sin(_) => pi * (k + 1) as f64 / (2.0 * (n + 1) as f64),
                };
                th.sin().powi(2) as f32
            })
            .collect()
    }
}

pub struct Spectral {
    nx: usize,
    ny: usize,
    ax: Axis,
    ay: Axis,
    sx: Vec<f32>,
    sy: Vec<f32>,
    norm: f32,
    tbuf: Vec<f32>,
}

impl Spectral {
    pub fn new(nx: usize, ny: usize, wx: Wall, wy: Wall) -> Self {
        let mut planner = DctPlanner::new();
        let ax = Axis::plan(&mut planner, wx, nx);
        let ay = Axis::plan(&mut planner, wy, ny);
        let norm = (ax.norm(nx) * ay.norm(ny)) as f32;
        Spectral { nx, ny, sx: ax.sin2(nx), sy: ay.sin2(ny), ax, ay, norm, tbuf: vec![0.0; nx * ny] }
    }

    /// Solves `(d0 - a h^2 lap) x = data` in place (`ny` rows of `nx`). A
    /// mode whose operator eigenvalue is zero comes out zero.
    pub fn solve(&mut self, data: &mut [f32], d0: f32, a: f32) {
        let (nx, ny) = (self.nx, self.ny);
        rows(&self.ax, data, nx, false);
        transpose(data, &mut self.tbuf, nx, ny);
        rows(&self.ay, &mut self.tbuf, ny, false);
        // Each tbuf row is one x mode; columns are y modes.
        let (sy, norm) = (&self.sy, self.norm);
        self.tbuf.par_chunks_mut(ny).zip(self.sx.par_iter()).for_each(|(row, &skx)| {
            for (v, &sky) in row.iter_mut().zip(sy) {
                let d = d0 + 4.0 * a * (skx + sky);
                *v = if d != 0.0 { *v * norm / d } else { 0.0 };
            }
        });
        rows(&self.ay, &mut self.tbuf, ny, true);
        transpose(&self.tbuf, data, ny, nx);
        rows(&self.ax, data, nx, true);
    }
}

/// Exact Poisson solve on the cell-centred tray grid with Neumann walls.
pub struct Poisson {
    spec: Spectral,
    h: f32,
}

impl Poisson {
    pub fn new(nx: usize, ny: usize, h: f32) -> Self {
        Poisson { spec: Spectral::new(nx, ny, Wall::Neumann, Wall::Neumann), h }
    }

    /// Solves `L p = rhs` (row-major, `ny` rows of `nx`). The mean of `rhs` is
    /// ignored (it is incompatible with Neumann walls) and `p` has zero mean.
    pub fn solve(&mut self, rhs: &[f32], p: &mut [f32]) {
        p.copy_from_slice(rhs);
        self.spec.solve(p, 0.0, -1.0 / (self.h * self.h));
    }
}

fn rows(axis: &Axis, data: &mut [f32], len: usize, inverse: bool) {
    let scratch_len = axis.scratch_len();
    data.par_chunks_mut(len).with_min_len(4).for_each_init(
        || vec![0.0f32; scratch_len],
        |scratch, row| {
            if inverse { axis.inverse(row, scratch) } else { axis.forward(row, scratch) }
        },
    );
}

/// `src` has `rows` rows of `cols`; `dst` gets `cols` rows of `rows`.
fn transpose(src: &[f32], dst: &mut [f32], cols: usize, rows: usize) {
    const B: usize = 32;
    dst.par_chunks_mut(rows * B).enumerate().for_each(|(bi, block)| {
        let c0 = bi * B;
        let nc = block.len() / rows;
        for r0 in (0..rows).step_by(B) {
            for c in c0..c0 + nc {
                let drow = &mut block[(c - c0) * rows..(c - c0 + 1) * rows];
                for r in r0..(r0 + B).min(rows) {
                    drow[r] = src[r * cols + c];
                }
            }
        }
    });
}

#[cfg(test)]
/// Applies the Neumann 5-point Laplacian (for tests and diagnostics).
pub fn laplacian(p: &[f32], out: &mut [f32], nx: usize, ny: usize, h: f32) {
    let ih2 = 1.0 / (h * h);
    for j in 0..ny {
        for i in 0..nx {
            let c = p[j * nx + i];
            let mut s = 0.0;
            if i > 0 {
                s += p[j * nx + i - 1] - c;
            }
            if i + 1 < nx {
                s += p[j * nx + i + 1] - c;
            }
            if j > 0 {
                s += p[(j - 1) * nx + i] - c;
            }
            if j + 1 < ny {
                s += p[(j + 1) * nx + i] - c;
            }
            out[j * nx + i] = s * ih2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_neumann_poisson_exactly() {
        let (nx, ny, h) = (64usize, 45usize, 0.1f32);
        let mut rng = fastrand::Rng::with_seed(7);
        let mut rhs: Vec<f32> = (0..nx * ny).map(|_| rng.f32() - 0.5).collect();
        let mean = rhs.iter().sum::<f32>() / rhs.len() as f32;
        rhs.iter_mut().for_each(|v| *v -= mean);
        let mut ps = Poisson::new(nx, ny, h);
        let mut p = vec![0.0; nx * ny];
        ps.solve(&rhs, &mut p);
        let mut lp = vec![0.0; nx * ny];
        laplacian(&p, &mut lp, nx, ny, h);
        let err = lp.iter().zip(&rhs).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-3, "max residual {err}");
    }

    #[test]
    fn solves_screened_problem_with_mixed_walls() {
        // (d0 - a h^2 lap) x = rhs, Dirichlet in x, Neumann in y.
        let (nx, ny) = (37usize, 29usize);
        let (d0, a) = (1.3f32, 2.7f32);
        let mut rng = fastrand::Rng::with_seed(11);
        let rhs: Vec<f32> = (0..nx * ny).map(|_| rng.f32() - 0.5).collect();
        let mut x = rhs.clone();
        Spectral::new(nx, ny, Wall::Dirichlet, Wall::Neumann).solve(&mut x, d0, a);
        let at = |i: isize, j: isize| -> f32 {
            if i < 0 || i >= nx as isize {
                return 0.0;
            }
            let j = j.clamp(0, ny as isize - 1);
            x[j as usize * nx + i as usize]
        };
        let mut err = 0.0f32;
        for j in 0..ny as isize {
            for i in 0..nx as isize {
                let c = at(i, j);
                let lap = at(i - 1, j) + at(i + 1, j) + at(i, j - 1) + at(i, j + 1) - 4.0 * c;
                let r = d0 * c - a * lap - rhs[j as usize * nx + i as usize];
                err = err.max(r.abs());
            }
        }
        assert!(err < 1e-4, "max residual {err}");
    }
}

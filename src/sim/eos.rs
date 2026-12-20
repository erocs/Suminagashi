//! Surface chemistry: each floating film is a 2D "gas" of surfactant with a
//! hard core of paint. Films push on each other through one shared surface
//! pressure `P*`, like bubbles competing for a fixed tray.
//!
//! Film equation of state (Langmuir with a hard core):
//! `Pi(A) = n Pi_max / (K (A - A_min) + n)`, so the equilibrium area at
//! pressure `P` is `A_eq(P) = A_min + n (Pi_max - P) / (K P)`.
//! The open bath is a dilute contaminant gas: `P = g / A`.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct FilmEos {
    /// Surfactant on the film.
    pub n: f64,
    /// Surface pressure ceiling, mN/m.
    pub pi_max: f64,
    /// Langmuir constant.
    pub k: f64,
    /// Hard-core area of the paint, cm^2.
    pub a_min: f64,
}

impl FilmEos {
    pub fn a_eq(&self, p: f64) -> f64 {
        if p >= self.pi_max || self.n <= 0.0 { self.a_min } else { self.a_min + self.n * (self.pi_max - p) / (self.k * p) }
    }

    pub fn pressure(&self, a: f64) -> f64 {
        if a <= self.a_min { self.pi_max } else { self.n * self.pi_max / (self.k * (a - self.a_min) + self.n) }
    }
}

/// One film in the pressure balance.
#[derive(Clone, Copy, Debug)]
pub struct Member {
    pub eos: FilmEos,
    /// Current visible area, cm^2.
    pub area: f64,
    /// Relaxation time toward equilibrium, s.
    pub tau: f64,
}

pub struct Balance {
    pub p_star: f64,
    /// New area of each member after `dt`.
    pub areas: Vec<f64>,
    pub bath_area: f64,
}

const P_LO: f64 = 1e-6;
const P_HI: f64 = 1e4;
/// Smallest area the open bath is treated as having, so it can reopen.
pub const BATH_MIN_AREA: f64 = 1e-4;

#[inline]
fn relaxed(a_eq: f64, a: f64, w: f64) -> f64 {
    // Exponential relaxation of ln(A): exact for any dt.
    (a_eq.ln() * (1.0 - w) + a.ln() * w).exp()
}

/// Members summed together; fixed, so a sum never depends on how the
/// threads split the work.
const CHUNK: usize = 1024;

/// One film's part in the balance: it ends a step at `c A_eq(P)^e`, where
/// `e = 1 - w` and `c = A^w`.
struct Term {
    eos: FilmEos,
    e: f64,
    c: f64,
}

impl Term {
    /// Area after the step at pressure `p`, and its derivative in `ln p`.
    #[inline]
    fn at(&self, p: f64) -> (f64, f64) {
        if self.e == 0.0 {
            return (self.c, 0.0);
        }
        let f = &self.eos;
        let a_eq = f.a_eq(p);
        let a = self.c * (self.e * a_eq.ln()).exp();
        // d A_eq / d ln p = -n Pi_max / (K p) below the ceiling.
        let slope = if p >= f.pi_max || f.n <= 0.0 { 0.0 } else { -f.n * f.pi_max / (f.k * p) };
        (a, self.e * a / a_eq * slope)
    }
}

/// Finds the shared surface pressure `P*` for which every film and the bath,
/// each relaxing toward its own equilibrium area for `dt`, exactly fill the
/// tray. Each relaxes in log-area with weight `w = exp(-dt / tau)`.
pub fn balance(members: &[Member], bath_gas: f64, bath_area: f64, bath_tau: f64, tray_area: f64, dt: f64) -> Balance {
    let terms: Vec<Term> = members
        .par_iter()
        .map(|m| {
            let w = (-dt / m.tau.max(1e-6)).exp();
            Term { eos: m.eos, e: 1.0 - w, c: m.area.max(m.eos.a_min).powf(w) }
        })
        .collect();
    let wb = (-dt / bath_tau.max(1e-6)).exp();
    let ab = bath_area.max(BATH_MIN_AREA);
    // Total area after the step at pressure e^x, less the tray, and its
    // derivative in x. It falls as x rises.
    let excess = |x: f64| -> (f64, f64) {
        let p = x.exp();
        let parts: Vec<(f64, f64)> = terms
            .par_chunks(CHUNK)
            .map(|ch| {
                ch.iter().fold((0.0, 0.0), |(s, d), t| {
                    let (a, da) = t.at(p);
                    (s + a, d + da)
                })
            })
            .collect();
        let (mut s, mut d) = parts.iter().fold((0.0, 0.0), |(s, d), &(a, da)| (s + a, d + da));
        let g = bath_gas / p;
        let b = relaxed(g.max(BATH_MIN_AREA), ab, wb);
        s += b;
        if g > BATH_MIN_AREA {
            d -= (1.0 - wb) * b;
        }
        (s - tray_area, d)
    };
    // Newton in ln p, kept inside a shrinking bracket and falling back to
    // bisection whenever a step would leave it.
    let (mut lo, mut hi) = (P_LO.ln(), P_HI.ln());
    let x = if excess(hi).0 >= 0.0 {
        hi
    } else if excess(lo).0 <= 0.0 {
        lo
    } else {
        let mut x = 0.5 * (lo + hi);
        for _ in 0..100 {
            let (f, d) = excess(x);
            if f > 0.0 {
                lo = x;
            } else {
                hi = x;
            }
            if f == 0.0 || hi - lo < 1e-14 {
                break;
            }
            let newton = if d < 0.0 { x - f / d } else { f64::NAN };
            let next = if newton > lo && newton < hi { newton } else { 0.5 * (lo + hi) };
            if (next - x).abs() < 1e-14 * x.abs().max(1.0) {
                x = next;
                break;
            }
            x = next;
        }
        x
    };
    let p = x.exp();
    let areas = terms.par_iter().map(|t| t.at(p).0).collect();
    let bath_area = relaxed((bath_gas / p).max(BATH_MIN_AREA), ab, wb);
    Balance { p_star: p, areas, bath_area }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn film(n: f64, pi_max: f64) -> FilmEos {
        FilmEos { n, pi_max, k: 1.0, a_min: 0.1 }
    }

    #[test]
    fn eos_inverse() {
        let f = film(0.3, 15.0);
        for &p in &[0.1, 1.0, 5.0, 14.0] {
            let a = f.a_eq(p);
            assert!((f.pressure(a) - p).abs() < 1e-9);
        }
    }

    #[test]
    fn balance_fills_tray_exactly() {
        let ms = vec![Member { eos: film(0.3, 15.0), area: 1.0, tau: 0.5 }, Member { eos: film(0.6, 20.0), area: 3.0, tau: 0.5 }];
        let tray = 100.0;
        let b = balance(&ms, 20.0, 96.0, 0.05, tray, 0.1);
        let sum: f64 = b.areas.iter().sum::<f64>() + b.bath_area;
        assert!((sum - tray).abs() < 1e-6, "{sum}");
    }

    #[test]
    fn newton_matches_bisection_on_a_crowd() {
        let mut rng = fastrand::Rng::with_seed(5);
        for case in 0..20 {
            let ms: Vec<Member> = (0..3000)
                .map(|_| Member {
                    eos: FilmEos { n: 0.01 + rng.f64(), pi_max: 5.0 + 30.0 * rng.f64(), k: 1.0, a_min: 1e-4 * rng.f64() },
                    area: 1e-5 + 0.05 * rng.f64(),
                    tau: if rng.u32(0..10) == 0 { 1e9 } else { 0.05 + rng.f64() },
                })
                .collect();
            let (gas, bath, tray) = (0.5 * rng.f64() + if case % 4 == 0 { 0.0 } else { 0.1 }, 10.0 * rng.f64(), 100.0);
            let dt = 1.0 / 60.0;
            let b = balance(&ms, gas, bath, 0.05, tray, dt);
            let sum: f64 = b.areas.iter().sum::<f64>() + b.bath_area;
            assert!((sum - tray).abs() < 1e-9 * tray, "case {case}: {sum}");
            // Plain bisection, as the solver used to be.
            let total = |p: f64| -> f64 {
                let films: f64 = ms.iter().map(|m| relaxed(m.eos.a_eq(p), m.area.max(m.eos.a_min), (-dt / m.tau).exp())).sum();
                films + relaxed((gas / p).max(BATH_MIN_AREA), bath.max(BATH_MIN_AREA), (-dt / 0.05f64).exp())
            };
            let (mut lo, mut hi) = (P_LO.ln(), P_HI.ln());
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if total(mid.exp()) > tray {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let want = (0.5 * (lo + hi)).exp();
            assert!((b.p_star - want).abs() <= 1e-9 * want, "case {case}: {} vs {want}", b.p_star);
        }
    }

    #[test]
    fn two_paints_settle_to_eos_ratio() {
        // A fully covered tray: two films only. At equilibrium both sit at
        // the same pressure, so their areas follow their own EOS.
        let a = film(0.5, 12.0);
        let b = film(1.5, 25.0);
        let mut ms = vec![Member { eos: a, area: 50.0, tau: 0.3 }, Member { eos: b, area: 50.0, tau: 0.3 }];
        let mut p = 0.0;
        for _ in 0..400 {
            let bal = balance(&ms, 0.0, 0.0, 0.05, 100.0, 0.05);
            p = bal.p_star;
            for (m, &na) in ms.iter_mut().zip(&bal.areas) {
                m.area = na;
            }
        }
        let ratio = ms[0].area / ms[1].area;
        let want = a.a_eq(p) / b.a_eq(p);
        assert!((ratio - want).abs() / want < 1e-3, "{ratio} vs {want}");
        assert!(ms[1].area > ms[0].area, "the stronger film wins");
    }
}

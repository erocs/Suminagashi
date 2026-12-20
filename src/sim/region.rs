//! A floating film of paint (or clear dispersant) and the nesting tree that
//! says which film each one landed in.

use super::contour::Contour;
use super::eos::FilmEos;
use super::paint::{FilmParams, Paint};
use super::raster::NONE;
use std::sync::Arc;

#[derive(Clone)]
pub struct Region {
    pub contour: Contour,
    pub paint: Arc<Paint>,
    pub film: FilmParams,
    /// Paint volume still floating, cm^3.
    pub volume: f64,
    pub eos: FilmEos,
    /// Spreading time, s.
    pub tau: f64,
    /// Index of the film this one landed in, or `NONE` for the open bath.
    pub parent: u32,
    /// Area enclosed by the contour, cm^2.
    pub area_poly: f64,
    /// Area of the film itself (enclosed minus the films inside it), cm^2.
    pub area_vis: f64,
    /// Dilatation rate imposed on the film, 1/s.
    pub s: f32,
    /// Whether the contour moved in the last frame.
    pub awake: bool,
    /// Outline points when the film was last checked for threads to pinch
    /// off.
    pub pinched_at: u32,
    /// Still a drop spreading out from where it landed, too small for the
    /// grid to draw its flow; that flow is worked out exactly instead. A
    /// film stops being young once it outgrows the grid's reach, and the
    /// pieces pinched off a film never are.
    pub young: bool,
}

/// Films thinner than this break into pinholes, cm.
pub const H_PINHOLE: f64 = 1.6e-4;

impl Region {
    /// Film thickness, cm.
    pub fn thickness(&self) -> f64 {
        self.volume / self.area_vis.max(1e-9)
    }

    #[cfg(test)]
    /// Current surface pressure of the film, mN/m.
    pub fn pressure(&self) -> f64 {
        self.eos.pressure(self.area_vis)
    }

    pub fn colour(&self, base: [f32; 3]) -> [f32; 3] {
        self.colour_at(base, 1.0)
    }

    /// Colour where the pigment lies `factor` times thicker than average.
    pub fn colour_at(&self, base: [f32; 3], factor: f32) -> [f32; 3] {
        let h = (self.thickness() as f32) * self.film.load * factor;
        self.paint.pigment.film_colour(h, base)
    }

    /// How badly the film has broken into pinholes: 0 at `H_PINHOLE` and
    /// thicker, 1 at half that.
    pub fn pinholes(&self) -> f32 {
        if self.paint.pigment.is_clear() {
            return 0.0;
        }
        ((H_PINHOLE - self.thickness()) / (0.5 * H_PINHOLE)).clamp(0.0, 1.0) as f32
    }
}

/// Recomputes `area_vis` from `area_poly` and returns the open bath area.
pub fn update_visible_areas(regions: &mut [Region], tray_area: f64) -> f64 {
    let mut child_sum = vec![0.0f64; regions.len()];
    let mut top = 0.0;
    for r in regions.iter() {
        if r.parent == NONE {
            top += r.area_poly;
        } else {
            child_sum[r.parent as usize] += r.area_poly;
        }
    }
    for (r, c) in regions.iter_mut().zip(child_sum) {
        r.area_vis = (r.area_poly - c).max(0.0);
    }
    (tray_area - top).max(0.0)
}

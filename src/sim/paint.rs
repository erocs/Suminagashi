//! Paint recipes: a pigment, how thick the paint is, and what disperses it.
//!
//! A recipe turns into the film parameters the surface-chemistry model uses:
//! how hard the film pushes (its surface-pressure ceiling `pi_max`), how much
//! surfactant it carries (`n`), how fast it spreads, and how it colours.

use serde::{Deserialize, Serialize};

/// Film thickness (cm) at which pigment `absorb` and `scatter` values are
/// specified: roughly a standard drop spread on a fresh bath.
pub const H_REF: f32 = 3.5e-4;

/// Range of [`Pigment::opacity`] for a mixed colour. Above zero, so a mixed
/// paint is never mistaken for clear.
pub const OPACITY_MIN: f32 = 0.01;
pub const OPACITY_MAX: f32 = 0.97;
/// Darkest glaze a mixed colour gets: past this a film is black anyway.
const ABSORB_MAX: f32 = 8.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pigment {
    pub name: String,
    /// Optical density per channel at `H_REF` (transparent glaze part).
    pub absorb: [f32; 3],
    /// Opacity coefficient at `H_REF`: how quickly the film hides what is
    /// under it and shows its masstone instead.
    pub scatter: f32,
    /// Colour of a thick, opaque layer (linear RGB).
    pub masstone: [f32; 3],
    /// How grainy the pigment looks (0..1).
    pub granulation: f32,
    /// Surface activity of the pigment's own binder, 0..1. Sumi's animal glue
    /// (nikawa) spreads it across clean water with no dispersant at all;
    /// earth pigments for ebru have none and rely on gall.
    #[serde(default)]
    pub binder: f32,
}

pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

pub fn hex_linear(hex: u32) -> [f32; 3] {
    let r = ((hex >> 16) & 0xff) as f32 / 255.0;
    let g = ((hex >> 8) & 0xff) as f32 / 255.0;
    let b = (hex & 0xff) as f32 / 255.0;
    [srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b)]
}

impl Pigment {
    fn new(name: &str, absorb: [f32; 3], scatter: f32, masstone: u32, granulation: f32) -> Self {
        Pigment { name: name.into(), absorb, scatter, masstone: hex_linear(masstone), granulation, binder: 0.0 }
    }

    fn binder(mut self, binder: f32) -> Self {
        self.binder = binder;
        self
    }

    pub fn clear() -> Self {
        Pigment::new("Clear", [0.0; 3], 0.0, 0xffffff, 0.0)
    }

    pub fn is_clear(&self) -> bool {
        self.scatter == 0.0 && self.absorb.iter().all(|&a| a == 0.0)
    }

    /// How much of the bath a film `H_REF` thick hides, 0..1.
    pub fn opacity(&self) -> f32 {
        1.0 - (-self.scatter).exp()
    }

    /// The same paint mixed to a new colour: a film `H_REF` thick over `base`
    /// shows `colour` (linear RGB). `opacity` is how much of the bath that film
    /// hides. A low value gives a transparent glaze that darkens in thick veins.
    /// A high value gives an opaque body colour that keeps its hue. A glaze can
    /// only darken what is under it, so a channel lighter than the bath must
    /// come from the opaque part. A paint too transparent to reach it falls
    /// short, as a real one would. Granulation and binder carry over.
    pub fn recoloured(&self, colour: [f32; 3], opacity: f32, base: [f32; 3]) -> Pigment {
        let op = opacity.clamp(OPACITY_MIN, OPACITY_MAX);
        let mut absorb = [0.0; 3];
        let mut masstone = [0.0; 3];
        for c in 0..3 {
            let want = colour[c].clamp(0.0, 1.0);
            let b = base[c].max(1e-4);
            if want <= b {
                // Glaze and masstone both at the colour, so any opacity shows it.
                absorb[c] = (b / want.max(1e-4)).ln().min(ABSORB_MAX);
                masstone[c] = want;
            } else {
                masstone[c] = (b + (want - b) / op).min(1.0);
            }
        }
        let hex = colour.map(|c| (linear_to_srgb(c) * 255.0).round() as u8);
        Pigment {
            name: format!("Custom #{:02x}{:02x}{:02x}", hex[0], hex[1], hex[2]),
            absorb,
            scatter: -(1.0 - op).ln(),
            masstone,
            granulation: if self.is_clear() { 0.2 } else { self.granulation },
            binder: self.binder,
        }
    }

    /// Colour of a film of thickness `h_eff` (cm) over a background `base`
    /// (linear RGB): Beer-Lambert glaze, blended toward the masstone by
    /// opacity. Every film is coloured against the bath or paper, never against
    /// another film, because floating films never overlap.
    pub fn film_colour(&self, h_eff: f32, base: [f32; 3]) -> [f32; 3] {
        let t = h_eff / H_REF;
        let opacity = 1.0 - (-self.scatter * t).exp();
        let mut out = [0.0; 3];
        for c in 0..3 {
            let glaze = base[c] * (-self.absorb[c] * t).exp();
            out[c] = glaze + (self.masstone[c] - glaze) * opacity;
        }
        out
    }
}

/// The traditional colours: earth and mineral pigments for ebru, plus the
/// sumi, ai and shu of suminagashi.
pub fn pigment_presets() -> Vec<Pigment> {
    vec![
        Pigment::new("Indigo", [2.3, 1.6, 0.55], 0.12, 0x1d2a55, 0.15),
        Pigment::new("Yellow ochre", [0.12, 0.42, 1.55], 0.85, 0xc9962f, 0.35),
        Pigment::new("Red earth", [0.35, 1.7, 1.9], 0.95, 0x9b3925, 0.4),
        Pigment::new("Burnt sienna", [0.45, 1.35, 1.95], 0.55, 0x8b4524, 0.3),
        Pigment::new("Raw umber", [1.15, 1.35, 1.65], 0.75, 0x4f3e2c, 0.45),
        Pigment::new("Lamp black", [3.0, 3.0, 3.0], 0.35, 0x161616, 0.1),
        Pigment::new("Zinc white", [0.02, 0.02, 0.05], 1.7, 0xf4f1e8, 0.2),
        Pigment::new("Rose", [0.25, 1.75, 0.85], 0.18, 0xb2365d, 0.1),
        Pigment::new("Verdigris", [1.55, 0.45, 0.8], 0.45, 0x3d8a79, 0.3),
        Pigment::new("Sumi", [1.05, 1.05, 1.03], 0.02, 0x121212, 0.05).binder(1.0),
        Pigment::new("Ai (indigo)", [0.75, 0.53, 0.2], 0.025, 0x1f3560, 0.05).binder(0.8),
        Pigment::new("Shu (vermilion)", [0.08, 1.55, 1.95], 0.9, 0xd23c1e, 0.25).binder(0.3),
        Pigment::clear(),
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Dispersant {
    OxGall,
    PhotoFlo,
    PineResin,
    None,
}

pub struct DispersantProps {
    pub name: &'static str,
    /// Extra surface pressure available at saturation, mN/m.
    pub pi_cap: f32,
    /// Langmuir constant (surfactant per cm^2 at half saturation).
    pub k: f32,
    /// Time for 63% of the spare dispersant a drop brings to dissolve
    /// into the bath, s.
    pub desorb: f32,
    pub blurb: &'static str,
}

impl Dispersant {
    pub const ALL: [Dispersant; 4] = [Dispersant::OxGall, Dispersant::PhotoFlo, Dispersant::PineResin, Dispersant::None];

    pub fn props(self) -> DispersantProps {
        match self {
            Dispersant::OxGall => DispersantProps {
                name: "Ox gall",
                pi_cap: 25.0,
                k: 1.0,
                desorb: 300.0,
                blurb: "The classic. Strong, and what the film can't hold dissolves into the bath within minutes, tiring it.",
            },
            Dispersant::PhotoFlo => DispersantProps {
                name: "Photo-Flo",
                pi_cap: 35.0,
                k: 0.6,
                desorb: 900.0,
                blurb: "Synthetic wetting agent. Very strong and slow to dissolve; easy to overdo.",
            },
            Dispersant::PineResin => DispersantProps {
                name: "Pine resin",
                pi_cap: 18.0,
                k: 1.5,
                desorb: 200.0,
                blurb: "Gentle, and quick to dissolve into the bath. The traditional suminagashi spreader.",
            },
            Dispersant::None => DispersantProps {
                name: "None",
                pi_cap: 0.0,
                k: 1.0,
                desorb: 1.0e9,
                blurb: "Paint alone. Unless its binder spreads it (sumi's glue does), it barely spreads and sinks on a crowded bath.",
            },
        }
    }
}

/// A paint as mixed on the palette.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Paint {
    pub pigment: Pigment,
    /// 0 = watery, 1 = thick and heavy with pigment.
    pub body: f32,
    pub dispersant: Dispersant,
    /// Dispersant dose, 0..1 (drops of gall per measure of paint).
    pub dose: f32,
}

/// Paint's own surface activity with no added dispersant, mN/m.
const PI0: f32 = 2.5;
/// Extra pressure ceiling and surfactant per microlitre from a fully
/// surface-active binder (`Pigment::binder` = 1).
const BINDER_PI: f32 = 6.0;
const BINDER_N_PER_UL: f32 = 0.035;
/// Dose at which the dispersant gives half its extra pressure.
const DOSE_HALF: f32 = 0.3;
/// Surfactant per microlitre per unit dose, and from the binder alone.
const N_PER_UL_DOSE: f32 = 0.09;
const N_PER_UL_BASE: f32 = 0.0015;
/// Spare dispersant in a drop for each unit its film holds.
const SPARE: f32 = 1.0;

/// Film parameters derived from a paint recipe.
#[derive(Clone, Copy, Debug)]
pub struct FilmParams {
    pub pi_max: f32,
    pub k: f32,
    /// Surfactant carried per microlitre of paint.
    pub n_per_ul: f32,
    /// Dispersant per microlitre beyond what the film holds; it dissolves
    /// into the bath and tires it.
    pub spare_per_ul: f32,
    /// Time for 63% of the spare dispersant to dissolve, s.
    pub desorb: f32,
    /// Multiplier on the bath's spreading time.
    pub tau_mult: f32,
    /// Multiplier on drop volume.
    pub volume_mult: f32,
    /// Pigment per unit film thickness, scales colour strength.
    pub load: f32,
}

impl Paint {
    pub fn new(pigment: Pigment, body: f32, dispersant: Dispersant, dose: f32) -> Self {
        Paint { pigment, body, dispersant, dose }
    }

    pub fn film(&self) -> FilmParams {
        let d = self.dispersant.props();
        let g = self.dose.max(0.0);
        let sat = if d.pi_cap > 0.0 { g / (g + DOSE_HALF) } else { 0.0 };
        let b = self.body.clamp(0.0, 1.0);
        let glue = self.pigment.binder.clamp(0.0, 1.0);
        let base = N_PER_UL_BASE + glue * BINDER_N_PER_UL;
        FilmParams {
            pi_max: PI0 + glue * BINDER_PI + d.pi_cap * sat,
            k: d.k,
            n_per_ul: if d.pi_cap > 0.0 { g * N_PER_UL_DOSE + base } else { base },
            spare_per_ul: if d.pi_cap > 0.0 { g * N_PER_UL_DOSE * SPARE } else { 0.0 },
            desorb: d.desorb,
            tau_mult: 1.0 + 3.0 * b,
            volume_mult: 0.7 + 0.6 * b,
            load: if self.pigment.is_clear() { 0.0 } else { 0.45 + 1.1 * b },
        }
    }

    pub fn presets() -> Vec<Paint> {
        let p = pigment_presets();
        let by = |name: &str| p.iter().find(|x| x.name == name).cloned().unwrap_or_else(Pigment::clear);
        vec![
            Paint::new(by("Indigo"), 0.45, Dispersant::OxGall, 0.30),
            Paint::new(by("Yellow ochre"), 0.5, Dispersant::OxGall, 0.35),
            Paint::new(by("Red earth"), 0.5, Dispersant::OxGall, 0.40),
            Paint::new(by("Burnt sienna"), 0.45, Dispersant::OxGall, 0.45),
            Paint::new(by("Raw umber"), 0.5, Dispersant::OxGall, 0.30),
            Paint::new(by("Lamp black"), 0.4, Dispersant::OxGall, 0.35),
            Paint::new(by("Zinc white"), 0.55, Dispersant::OxGall, 0.55),
            Paint::new(by("Rose"), 0.4, Dispersant::OxGall, 0.40),
            Paint::new(by("Verdigris"), 0.45, Dispersant::OxGall, 0.35),
            Paint::new(by("Sumi"), 0.2, Dispersant::None, 0.0),
            Paint::new(by("Ai (indigo)"), 0.2, Dispersant::None, 0.0),
            Paint::new(by("Shu (vermilion)"), 0.3, Dispersant::PineResin, 0.15),
            Paint::new(Pigment::clear(), 0.0, Dispersant::PineResin, 0.35),
        ]
    }

    pub fn label(&self) -> String {
        format!("{} · {} {:.0}%", self.pigment.name, self.dispersant.props().name, self.dose * 100.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn more_gall_pushes_harder() {
        let mut p = Paint::presets()[0].clone();
        p.dose = 0.1;
        let weak = p.film();
        p.dose = 0.6;
        let strong = p.film();
        assert!(strong.pi_max > weak.pi_max);
        assert!(strong.n_per_ul > weak.n_per_ul);
    }

    #[test]
    fn thin_film_shows_base_thick_film_shows_masstone() {
        let p = &pigment_presets()[1];
        let base = [0.9, 0.9, 0.9];
        let thin = p.film_colour(1e-7, base);
        let thick = p.film_colour(1.0, base);
        for c in 0..3 {
            assert!((thin[c] - base[c]).abs() < 1e-3);
            assert!((thick[c] - p.masstone[c]).abs() < 1e-3);
        }
    }

    /// The colours a mixed paint is tried on: darker than the bath, lighter
    /// in a channel or two, greys, black and white.
    fn colours() -> Vec<[f32; 3]> {
        let mut rng = fastrand::Rng::with_seed(11);
        let mut v: Vec<[f32; 3]> = (0..300).map(|_| [rng.f32(), rng.f32(), rng.f32()]).collect();
        v.extend([[0.0; 3], [1.0; 3], [0.5; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.9, 0.85, 0.1]]);
        v
    }

    #[test]
    fn a_mixed_colour_shows_at_the_reference_thickness() {
        let base = hex_linear(0xeee8d8);
        let start = pigment_presets()[0].clone();
        for colour in colours() {
            for opacity in [0.0, 0.05, 0.3, 0.6, 1.0] {
                let p = start.recoloured(colour, opacity, base);
                let got = p.film_colour(H_REF, base);
                for c in 0..3 {
                    if colour[c] <= base[c] {
                        // Darker than the bath: always exact (black to within the darkest glaze).
                        assert!((got[c] - colour[c]).abs() < 1e-3, "{colour:?} at {opacity}: {got:?}");
                    } else {
                        // Lighter: only opacity gets there, and it never overshoots.
                        assert!(got[c] <= colour[c] + 1e-4 && got[c] >= base[c] - 1e-4, "{colour:?} at {opacity}: {got:?}");
                    }
                }
                assert!(!p.is_clear(), "{colour:?} at {opacity} mixed to clear");
                assert!(p.absorb.iter().chain(&p.masstone).chain([&p.scatter]).all(|x| x.is_finite() && *x >= 0.0));
            }
        }
        // Opaque enough, white shows white; a glaze cannot lighten the bath at all.
        let white = start.recoloured([1.0; 3], OPACITY_MAX, base).film_colour(H_REF, base);
        assert!(white.iter().all(|&c| c > 0.99), "{white:?}");
        let glaze = start.recoloured([1.0; 3], 0.0, base).film_colour(H_REF, base);
        assert!((0..3).all(|c| glaze[c] - base[c] < 0.01), "{glaze:?}");
    }

    #[test]
    fn a_glaze_deepens_in_veins_and_a_body_colour_holds() {
        let base = hex_linear(0xeee8d8);
        let colour = hex_linear(0x3a7bd5);
        let start = pigment_presets()[0].clone();
        let lum = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let glaze = start.recoloured(colour, 0.05, base);
        let body = start.recoloured(colour, 0.9, base);
        for h in [2.0, 4.0, 8.0].map(|k| k * H_REF) {
            assert!(lum(glaze.film_colour(h, base)) < 0.7 * lum(colour), "the glaze stayed light at {h}");
            let held = body.film_colour(h, base);
            assert!((0..3).all(|c| (held[c] - colour[c]).abs() < 0.03), "the body colour drifted to {held:?} at {h}");
        }
        // Thin films are paler than the colour, whichever kind.
        for p in [&glaze, &body] {
            assert!(lum(p.film_colour(0.3 * H_REF, base)) > lum(colour));
        }
    }

    #[test]
    fn mixing_keeps_the_paint_and_reads_back() {
        let base = hex_linear(0xeee8d8);
        let sumi = pigment_presets().into_iter().find(|p| p.name == "Sumi").unwrap();
        let red = sumi.recoloured(hex_linear(0xc03020), 0.4, base);
        assert_eq!(red.binder, sumi.binder);
        assert_eq!(red.granulation, sumi.granulation);
        assert_eq!(red.name, "Custom #c03020");
        assert!((red.opacity() - 0.4).abs() < 1e-5);
        // Mixed from clear, it gets some grain of its own.
        assert!(Pigment::clear().recoloured(hex_linear(0xc03020), 0.4, base).granulation > 0.0);
        // Out-of-range opacity is held to the range, and never makes it clear.
        let p = sumi.recoloured(base, -1.0, base);
        assert!(!p.is_clear() && (p.opacity() - OPACITY_MIN).abs() < 1e-5);
        assert!((sumi.recoloured(base, 2.0, base).opacity() - OPACITY_MAX).abs() < 1e-5);
    }
}

//! The bath: plain water for suminagashi, or a sized bath (carrageenan,
//! gum tragacanth) for ebru.

use super::paint::hex_linear;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BathKind {
    Water,
    Carrageenan,
    Kitre,
    Custom,
}

impl BathKind {
    pub const ALL: [BathKind; 4] = [BathKind::Water, BathKind::Carrageenan, BathKind::Kitre, BathKind::Custom];

    pub fn name(self) -> &'static str {
        match self {
            BathKind::Water => "Water (suminagashi)",
            BathKind::Carrageenan => "Carrageenan size",
            BathKind::Kitre => "Kitre (tragacanth)",
            BathKind::Custom => "Custom",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BathParams {
    pub kind: BathKind,
    /// Surface kinematic viscosity, cm^2/s. Wider tool wakes.
    pub nu: f32,
    /// Drag from the bath's depth, 1/s. How fast motion stops.
    pub beta: f32,
    /// Momentum is carried along by the flow.
    pub inertial: bool,
    /// Spreading time of a drop, s.
    pub tau: f32,
    /// Thickest film the bath can hold up, cm. Thicker drops partly sink.
    pub h_max: f32,
    /// Air currents across the surface, 0..1.
    pub drafts: f32,
    /// Top speed of a stylus dragged through the bath, cm/s.
    pub tool_speed: f32,
    /// Colour of the bath seen over the tray floor (linear RGB).
    pub colour: [f32; 3],
}

impl BathParams {
    pub fn preset(kind: BathKind) -> Self {
        match kind {
            BathKind::Water => BathParams {
                kind,
                nu: 0.03,
                beta: 0.12,
                inertial: true,
                tau: 0.25,
                h_max: 3.0e-3,
                drafts: 0.15,
                tool_speed: 22.0,
                colour: hex_linear(0xe6ebec),
            },
            BathKind::Carrageenan => BathParams {
                kind,
                nu: 0.6,
                beta: 2.5,
                inertial: true,
                tau: 0.5,
                h_max: 5.0e-3,
                drafts: 0.0,
                tool_speed: 14.0,
                colour: hex_linear(0xeee8d8),
            },
            BathKind::Kitre => BathParams {
                kind,
                nu: 1.5,
                beta: 8.0,
                inertial: false,
                tau: 0.9,
                h_max: 6.0e-3,
                drafts: 0.0,
                tool_speed: 9.0,
                colour: hex_linear(0xe9e0c8),
            },
            BathKind::Custom => BathParams { kind, ..BathParams::preset(BathKind::Carrageenan) },
        }
    }
}

/// Changing state of the bath surface.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BathState {
    /// Contamination of the open surface as an ideal 2D gas: `P = g / A`,
    /// in mN/m * cm^2. Films crowding the bath compress it; threads pinched
    /// off the films add to it.
    pub gas: f64,
    /// Spare dispersant the drops brought beyond what their films hold,
    /// still dissolving into the water: (time to dissolve 63% of it in s,
    /// amount).
    #[serde(default)]
    pub dissolving: Vec<(f32, f64)>,
    /// Dispersant dissolved in the water.
    #[serde(default)]
    pub dissolved: f64,
}

/// Surface pressure of a freshly skimmed bath, mN/m.
pub const P_FRESH: f64 = 0.2;
/// Contamination gas per unit of surfactant pinched off into the bath.
pub const GAS_PER_SURFACTANT: f64 = 15.0;
/// Most that dispersant dissolved in the water can tire the bath, mN/m.
pub const TIRED_MAX: f64 = 6.0;
/// Dispersant dissolved that tires the bath halfway to `TIRED_MAX`.
pub const TIRED_HALF: f64 = 20.0;

impl BathState {
    pub fn fresh(tray_area: f64) -> Self {
        BathState { gas: P_FRESH * tray_area, dissolving: Vec::new(), dissolved: 0.0 }
    }

    /// How much the dissolved dispersant lowers the tension of the whole
    /// surface, mN/m. It lowers it under the films as much as around them,
    /// so it pushes no film; but a new drop can only bring the tension
    /// down to the same floor as before, so it has that much less to
    /// spread with.
    pub fn tired(&self) -> f64 {
        TIRED_MAX * self.dissolved / (self.dissolved + TIRED_HALF)
    }

    /// Adds a drop's spare dispersant, which dissolves over `secs`.
    pub fn spare(&mut self, amount: f64, secs: f32) {
        if amount <= 0.0 {
            return;
        }
        match self.dissolving.iter_mut().find(|(s, _)| *s == secs) {
            Some((_, a)) => *a += amount,
            None => self.dissolving.push((secs, amount)),
        }
    }

    /// Dissolves the spare dispersant for `dt` seconds, `speed` times as
    /// fast as it really would.
    pub fn dissolve(&mut self, dt: f64, speed: f64) {
        if speed <= 0.0 {
            return;
        }
        for (secs, amount) in self.dissolving.iter_mut() {
            let dn = *amount * (1.0 - (-dt * speed / *secs as f64).exp());
            *amount -= dn;
            self.dissolved += dn;
        }
        self.dissolving.retain(|&(_, a)| a > 1e-9);
    }
}

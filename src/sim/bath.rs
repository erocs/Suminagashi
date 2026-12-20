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
    /// in mN/m * cm^2. Rises as dispersant leaks off the films.
    pub gas: f64,
}

/// Surface pressure of a freshly skimmed bath, mN/m.
pub const P_FRESH: f64 = 0.2;
/// Contamination gas per unit of surfactant leaked into the bath.
pub const GAS_PER_SURFACTANT: f64 = 15.0;

impl BathState {
    pub fn fresh(tray_area: f64) -> Self {
        BathState { gas: P_FRESH * tray_area }
    }
}

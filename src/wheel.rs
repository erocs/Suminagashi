//! A colour wheel for mixing any colour of paint: a disc of hue (around) and
//! saturation (outward), with a brightness bar under it.

use eframe::egui::{self, Color32, Mesh, Pos2, Sense, Stroke, Vec2, vec2};
use std::f32::consts::TAU;

/// A colour as hue, saturation and value in sRGB (gamma) space, each 0..1, so
/// equal steps on the wheel look equal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hsv {
    pub h: f32,
    pub s: f32,
    pub v: f32,
}

impl Hsv {
    pub fn to_srgb(self) -> [f32; 3] {
        let h = self.h.rem_euclid(1.0) * 6.0;
        let c = self.v * self.s;
        let x = c * (1.0 - (h % 2.0 - 1.0).abs());
        let (r, g, b) = match h as u32 {
            0 => (c, x, 0.0),
            1 => (x, c, 0.0),
            2 => (0.0, c, x),
            3 => (0.0, x, c),
            4 => (x, 0.0, c),
            _ => (c, 0.0, x),
        };
        let m = self.v - c;
        [r + m, g + m, b + m]
    }

    /// A grey has no hue of its own, so it keeps `hue`: the wheel's marker
    /// stays put while the colour is drained and brought back.
    pub fn from_srgb(rgb: [f32; 3], hue: f32) -> Hsv {
        let [r, g, b] = rgb.map(|c| c.clamp(0.0, 1.0));
        let max = r.max(g).max(b);
        let d = max - r.min(g).min(b);
        let s = if max > 0.0 { d / max } else { 0.0 };
        let h = if d < 1e-4 {
            hue
        } else if max == r {
            ((g - b) / d).rem_euclid(6.0) / 6.0
        } else if max == g {
            ((b - r) / d + 2.0) / 6.0
        } else {
            ((r - g) / d + 4.0) / 6.0
        };
        Hsv { h, s, v: max }
    }

    pub fn colour32(self) -> Color32 {
        let [r, g, b] = self.to_srgb().map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
        Color32::from_rgb(r, g, b)
    }
}

/// `#rrggbb` for an sRGB colour.
pub fn to_hex(srgb: [f32; 3]) -> String {
    let [r, g, b] = srgb.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
    format!("#{r:02x}{g:02x}{b:02x}")
}

/// Reads `#rrggbb`, `rrggbb` or the short `#rgb`.
pub fn parse_hex(text: &str) -> Option<[f32; 3]> {
    let t = text.trim().trim_start_matches('#');
    if !t.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let v = u32::from_str_radix(t, 16).ok()?;
    let (r, g, b) = match t.len() {
        6 => ((v >> 16) & 0xff, (v >> 8) & 0xff, v & 0xff),
        3 => (((v >> 8) & 0xf) * 17, ((v >> 4) & 0xf) * 17, (v & 0xf) * 17),
        _ => return None,
    };
    Some([r, g, b].map(|c| c as f32 / 255.0))
}

/// Where hue `h` and saturation `s` sit on a disc of radius `r` around `c`.
/// Red is to the right and the hues turn anticlockwise.
fn disc_point(c: Pos2, r: f32, h: f32, s: f32) -> Pos2 {
    let a = h * TAU;
    c + r * s * vec2(a.cos(), -a.sin())
}

/// A ring marker that shows on both light and dark colours.
fn marker(painter: &egui::Painter, at: Pos2, radius: f32) {
    painter.circle_stroke(at, radius + 1.0, Stroke::new(1.5, Color32::BLACK));
    painter.circle_stroke(at, radius, Stroke::new(1.5, Color32::WHITE));
}

/// The hue and saturation disc. Click or drag on it to choose; the response is
/// marked changed when the colour moved.
pub fn disc(ui: &mut egui::Ui, hsv: &mut Hsv, size: f32) -> egui::Response {
    let (rect, mut resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::click_and_drag());
    let c = rect.center();
    let r = 0.5 * size - 3.0;
    if let Some(p) = resp.interact_pointer_pos() {
        let d = p - c;
        // At the very centre the hue is undefined: keep the one there was.
        let h = if d.length() < 0.5 { hsv.h } else { ((-d.y).atan2(d.x) / TAU).rem_euclid(1.0) };
        let next = Hsv { h, s: (d.length() / r).min(1.0), v: hsv.v };
        if next != *hsv {
            *hsv = next;
            resp.mark_changed();
        }
    }
    if ui.is_rect_visible(rect) {
        const RINGS: u32 = 12;
        const SEGS: u32 = 96;
        let mut mesh = Mesh::default();
        mesh.colored_vertex(c, Hsv { s: 0.0, ..*hsv }.colour32());
        for k in 1..=RINGS {
            let s = k as f32 / RINGS as f32;
            for j in 0..SEGS {
                let h = j as f32 / SEGS as f32;
                mesh.colored_vertex(disc_point(c, r, h, s), Hsv { h, s, v: hsv.v }.colour32());
            }
        }
        let at = |k: u32, j: u32| 1 + (k - 1) * SEGS + j % SEGS;
        for j in 0..SEGS {
            mesh.add_triangle(0, at(1, j), at(1, j + 1));
            for k in 1..RINGS {
                mesh.add_triangle(at(k, j), at(k + 1, j), at(k + 1, j + 1));
                mesh.add_triangle(at(k, j), at(k + 1, j + 1), at(k, j + 1));
            }
        }
        let painter = ui.painter();
        painter.add(mesh);
        painter.circle_stroke(c, r, Stroke::new(1.0, Color32::from_gray(90)));
        marker(painter, disc_point(c, r, hsv.h, hsv.s), 5.0);
    }
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::accesskit::Role::ColorWell, true, "Colour wheel"));
    resp
}

/// The brightness bar, black at the left to the full colour at the right.
pub fn value_bar(ui: &mut egui::Ui, hsv: &mut Hsv, width: f32) -> egui::Response {
    let (rect, mut resp) = ui.allocate_exact_size(vec2(width, 16.0), Sense::click_and_drag());
    let span = rect.shrink2(vec2(4.0, 0.0));
    if let Some(p) = resp.interact_pointer_pos() {
        let v = ((p.x - span.left()) / span.width()).clamp(0.0, 1.0);
        if v != hsv.v {
            hsv.v = v;
            resp.mark_changed();
        }
    }
    if ui.is_rect_visible(rect) {
        const STEPS: u32 = 24;
        let mut mesh = Mesh::default();
        for k in 0..=STEPS {
            let v = k as f32 / STEPS as f32;
            let col = Hsv { v, ..*hsv }.colour32();
            let x = egui::lerp(span.x_range(), v);
            mesh.colored_vertex(Pos2::new(x, span.top()), col);
            mesh.colored_vertex(Pos2::new(x, span.bottom()), col);
            if k > 0 {
                let i = 2 * k;
                mesh.add_triangle(i - 2, i - 1, i);
                mesh.add_triangle(i - 1, i + 1, i);
            }
        }
        let painter = ui.painter();
        painter.add(mesh);
        painter.rect_stroke(span, 2.0, Stroke::new(1.0, Color32::from_gray(90)), egui::StrokeKind::Outside);
        let x = egui::lerp(span.x_range(), hsv.v);
        marker(painter, Pos2::new(x, span.center().y), 4.0);
    }
    resp.widget_info(|| egui::WidgetInfo::slider(true, hsv.v as f64, "Brightness"));
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hsv_round_trips() {
        let mut rng = fastrand::Rng::with_seed(3);
        for _ in 0..2000 {
            let c = [rng.f32(), rng.f32(), rng.f32()];
            let back = Hsv::from_srgb(c, 0.0).to_srgb();
            for k in 0..3 {
                assert!((back[k] - c[k]).abs() < 1e-5, "{c:?} came back as {back:?}");
            }
        }
        let red = Hsv { h: 0.0, s: 1.0, v: 1.0 }.to_srgb();
        let green = Hsv { h: 1.0 / 3.0, s: 1.0, v: 1.0 }.to_srgb();
        let blue = Hsv { h: 2.0 / 3.0, s: 1.0, v: 1.0 }.to_srgb();
        assert_eq!((red, green, blue), ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]));
    }

    #[test]
    fn a_grey_keeps_its_hue() {
        let g = Hsv::from_srgb([0.4, 0.4, 0.4], 0.62);
        assert_eq!((g.h, g.s), (0.62, 0.0));
    }

    #[test]
    fn hex_reads_and_writes() {
        assert_eq!(parse_hex("#ff8000"), Some([1.0, 128.0 / 255.0, 0.0]));
        assert_eq!(parse_hex(" 0a0b0c "), Some([10.0 / 255.0, 11.0 / 255.0, 12.0 / 255.0]));
        assert_eq!(parse_hex("#f80"), Some([1.0, 136.0 / 255.0, 0.0]));
        for bad in ["", "#", "#12345", "#1234567", "#gg0000", "+12345", "#-1234"] {
            assert_eq!(parse_hex(bad), None, "{bad:?}");
        }
        assert_eq!(to_hex([1.0, 128.0 / 255.0, 0.0]), "#ff8000");
    }
}

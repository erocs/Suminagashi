//! Prints: paper laid on the floating pattern and lifted off. The sheet takes
//! every film at once, so a print is the bath seen from underneath, a mirror
//! image. The paper adds its own character: fibres, an uneven take-up of ink
//! (patchy unless the sheet was treated with alum) and, when air is trapped
//! under it, small bare specks.

pub mod svg;

use crate::render::headless::read_back;
use crate::render::{Camera, Scene, Target, TrayRenderer};
use crate::sim::geom::V2;
use crate::sim::paint::{hex_linear, linear_to_srgb, srgb_to_linear};
use crate::sim::{TRAY_H, TRAY_W};
use eframe::wgpu;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Width of an exported print, pixels (about 300 dpi for a 50 cm sheet
/// would be 5900; this is close).
pub const EXPORT_W: u32 = 6000;
/// Width of the preview shown in the gallery, pixels.
pub const PREVIEW_W: u32 = 1400;
/// Largest piece rendered at once.
const TILE: u32 = 2048;
/// Extra pixels drawn on each side of a tile that meets another, covering
/// the resolve filter's reach.
const APRON: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Paper {
    /// Linear RGB of the bare sheet.
    pub colour: [f32; 3],
    /// Treated with alum, so the paint bonds evenly.
    pub alum: bool,
    /// Air trapped under the sheet as it was laid.
    pub bubbles: bool,
}

/// Sheet colours to choose from.
pub const PAPERS: [(&str, u32); 3] = [("White", 0xf6f3ec), ("Cream", 0xf1e8d2), ("Buff", 0xe4d4b2)];

impl Default for Paper {
    fn default() -> Self {
        Paper { colour: hex_linear(PAPERS[0].1), alum: true, bubbles: false }
    }
}

impl Paper {
    /// Reads a comma-separated description such as `cream,untreated,bubbles`.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut p = Paper::default();
        for word in text.split(',').map(|w| w.trim().to_ascii_lowercase()).filter(|w| !w.is_empty()) {
            match word.as_str() {
                "alum" => p.alum = true,
                "untreated" => p.alum = false,
                "bubbles" => p.bubbles = true,
                w => match PAPERS.iter().find(|(n, _)| n.eq_ignore_ascii_case(w)) {
                    Some((_, hex)) => p.colour = hex_linear(*hex),
                    None => return Err(format!("unknown paper '{w}': use alum, untreated, bubbles, white, cream or buff")),
                },
            }
        }
        Ok(p)
    }
}

/// One lifted sheet.
#[derive(Clone)]
pub struct Print {
    /// The films as they were lifted, coloured against the paper.
    pub scene: Arc<Scene>,
    pub paper: Paper,
    /// Varies the paper texture from sheet to sheet.
    pub seed: u64,
}

/// The camera that sees the whole sheet, `width` pixels wide, mirrored.
pub fn camera(width: u32) -> Camera {
    let scale = width as f32 / TRAY_W;
    let height = (TRAY_H * scale).round().max(1.0) as u32;
    Camera { center: V2::new(0.5 * TRAY_W, 0.5 * TRAY_H), scale, size: [width, height], mirror: true }
}

/// Renders a print `width` pixels wide, in tiles, and puts the paper's
/// texture on it. `renderer` is left holding the print's scene.
pub fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut TrayRenderer,
    print: &Print,
    width: u32,
) -> Result<image::RgbaImage, String> {
    let cam = camera(width);
    let [w, h] = cam.size;
    renderer.upload(device, queue, &print.scene);
    let tile = TILE.min(device.limits().max_texture_dimension_2d - 2 * APRON);
    let mut img = image::RgbaImage::new(w, h);
    let mut target: Option<Target> = None;
    for ty in (0..h).step_by(tile as usize) {
        for tx in (0..w).step_by(tile as usize) {
            let inner = [tile.min(w - tx), tile.min(h - ty)];
            // Every tile sees the same mapping as the whole picture. The
            // resolve filter reaches into neighbouring pixels, so each tile
            // is drawn a little into the tiles beside it, or there would be
            // a seam where they meet. (At the edge of the sheet it stops.)
            let (left, top) = (if tx > 0 { APRON } else { 0 }, if ty > 0 { APRON } else { 0 });
            let right = if tx + inner[0] < w { APRON } else { 0 };
            let bottom = if ty + inner[1] < h { APRON } else { 0 };
            let size = [left + inner[0] + right, top + inner[1] + bottom];
            let corner = V2::new(tx as f32 - left as f32, ty as f32 - top as f32);
            let center = cam.to_tray(corner + V2::new(0.5 * size[0] as f32, 0.5 * size[1] as f32));
            let tc = Camera { center, size, ..cam };
            if target.as_ref().is_none_or(|t| t.size != size) {
                target = Some(Target::new(device, size, renderer.msaa));
            }
            let t = target.as_ref().expect("target was just made");
            renderer.render(device, queue, t, &tc);
            let part = read_back(device, queue, &t.texture, size[0], size[1])?;
            let part = image::imageops::crop_imm(&part, left, top, inner[0], inner[1]).to_image();
            image::imageops::replace(&mut img, &part, tx as i64, ty as i64);
        }
    }
    compose(&mut img, &print.paper, &cam, print.seed);
    Ok(img)
}

fn hash(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x8da6_b343) ^ (iy as u32).wrapping_mul(0xd816_3841) ^ seed.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0x00ff_ffff) as f32 / 16_777_215.0
}

/// Smooth value noise in [0, 1].
fn noise(x: f32, y: f32, seed: u32) -> f32 {
    let (fx, fy) = (x.floor(), y.floor());
    let (ix, iy) = (fx as i32, fy as i32);
    let (tx, ty) = (x - fx, y - fy);
    let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let a = hash(ix, iy, seed);
    let b = hash(ix + 1, iy, seed);
    let c = hash(ix, iy + 1, seed);
    let d = hash(ix + 1, iy + 1, seed);
    let top = a + (b - a) * sx;
    let bottom = c + (d - c) * sx;
    top + (bottom - top) * sy
}

/// Two octaves of value noise at `freq` cycles per cm, in [0, 1].
fn cloud(p: V2, freq: f32, seed: u32) -> f32 {
    (2.0 * noise(p.x * freq, p.y * freq, seed) + noise(p.x * freq * 2.3, p.y * freq * 2.3, seed ^ 0x55)) / 3.0
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Paper fibres: thin streaks a few millimetres long lying every which way,
/// in [-1, 1].
fn fibres(p: V2, seed: u32) -> f32 {
    // Several layers at odd angles, each fading in and out over the sheet,
    // so no direction dominates anywhere.
    const ANGLES: [f32; 5] = [0.21, 0.83, 1.62, 2.24, 2.87];
    let mut sum = 0.0;
    for (k, a) in ANGLES.iter().enumerate() {
        let layer = seed ^ (k as u32).wrapping_mul(0x9e37_79b9);
        let presence = smoothstep(0.35, 0.75, noise(p.x * 0.9, p.y * 0.9, layer ^ 0x1234));
        if presence <= 0.0 {
            continue;
        }
        let (s, c) = a.sin_cos();
        let u = c * p.x + s * p.y;
        let v = -s * p.x + c * p.y;
        let n = noise(u * 2.2, v * 50.0, layer);
        sum += presence * smoothstep(0.65, 0.92, n);
    }
    // Mostly bare sheet, now and then a lighter fibre.
    sum.min(1.0) * 2.0 - 0.3
}

/// Adds the paper to a rendered print: uneven take-up of the paint, air
/// specks and fibres. Works in tray centimetres, so the texture is the same
/// at any resolution; detail finer than a pixel fades out.
pub fn compose(img: &mut image::RgbaImage, paper: &Paper, cam: &Camera, seed: u64) {
    let lut: Vec<f32> = (0..256).map(|i| srgb_to_linear(i as f32 / 255.0)).collect();
    let s32 = (seed ^ (seed >> 32)) as u32;
    let mut rng = fastrand::Rng::with_seed(seed);
    let specks: Vec<(V2, f32)> = if paper.bubbles {
        (0..rng.usize(5..14)).map(|_| (V2::new(rng.f32() * TRAY_W, rng.f32() * TRAY_H), 0.05 + 0.3 * rng.f32() * rng.f32())).collect()
    } else {
        Vec::new()
    };
    // Fibres are ~0.02 cm wide: show them only where a pixel can.
    let fibre_amp = 0.022 * smoothstep(40.0, 120.0, cam.scale);
    let grain_amp = 0.012 * smoothstep(20.0, 80.0, cam.scale);
    let base = paper.colour;
    let w = img.width() as usize;
    img.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let mut grain = fastrand::Rng::with_seed(seed ^ (y as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        for (x, px) in row.chunks_exact_mut(4).enumerate() {
            let p = cam.to_tray(V2::new(x as f32 + 0.5, y as f32 + 0.5));
            let mut take = if paper.alum {
                0.94 + 0.06 * cloud(p, 0.4, s32)
            } else {
                // Unsized paper drinks the paint unevenly: blotches and pale patches.
                let blotch = cloud(p, 0.55, s32);
                let fine = noise(p.x * 3.0, p.y * 3.0, s32 ^ 0x77);
                0.3 + 0.55 * smoothstep(0.3, 0.7, blotch) + 0.1 * fine
            };
            for &(c, r) in &specks {
                let d = p.dist(c);
                if d < 1.3 * r {
                    take *= smoothstep(0.7 * r, 1.25 * r, d);
                }
            }
            let shade = 1.0 + fibre_amp * fibres(p, s32) + grain_amp * (grain.f32() - 0.5);
            for c in 0..3 {
                let v = lut[px[c] as usize];
                let out = (base[c] + (v - base[c]) * take) * shade;
                px[c] = (linear_to_srgb(out.clamp(0.0, 1.0)) * 255.0).round() as u8;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn print_camera_mirrors_the_tray_onto_the_sheet() {
        let cam = camera(1000);
        assert_eq!(cam.size[0], 1000);
        let left = cam.to_px(V2::new(0.0, 0.0));
        let right = cam.to_px(V2::new(TRAY_W, TRAY_H));
        // The sheet height rounds to whole pixels, so y may be off by half a pixel.
        assert!((left.x - 1000.0).abs() < 1e-3 && left.y.abs() < 0.5, "{left:?}");
        assert!(right.x.abs() < 1e-3 && (right.y - cam.size[1] as f32).abs() < 0.5, "{right:?}");
    }

    #[test]
    fn plain_paper_keeps_its_colour() {
        let paper = Paper { bubbles: false, ..Default::default() };
        let cam = camera(64);
        let b = |c: f32| (linear_to_srgb(c) * 255.0).round() as u8;
        let px = [b(paper.colour[0]), b(paper.colour[1]), b(paper.colour[2]), 255];
        let mut img = image::RgbaImage::from_pixel(cam.size[0], cam.size[1], image::Rgba(px));
        compose(&mut img, &paper, &cam, 7);
        for p in img.pixels() {
            for c in 0..3 {
                assert!((p.0[c] as i32 - px[c] as i32).abs() <= 2, "{:?} vs {px:?}", p.0);
            }
        }
    }
}

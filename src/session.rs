//! Saved sessions: the bath with every film on it, the palette, and the bath
//! and paper settings.
//!
//! A file is an 8-byte magic and a version, then one deflated stream: a JSON
//! header describing the films, followed by every film's points and material
//! midpoints as little-endian `f32` pairs, then the surface's material map
//! (where its grain came from) if anything has moved it. A bath with a
//! million vertices stays compact and quick to read. The bath's flow is not kept: a loaded
//! session starts on still water, as after an undo.

use crate::print::Paper;
use crate::sim::Simulation;
use crate::sim::bath::{BathParams, BathState};
use crate::sim::contour::{Contour, signed_area};
use crate::sim::eos::FilmEos;
use crate::sim::geom::{Rect, V2};
use crate::sim::paint::Paint;
use crate::sim::raster::NONE;
use crate::sim::region::Region;
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"SUMINAGA";
const VERSION: u32 = 1;
/// File extension for saved sessions.
pub const EXTENSION: &str = "sumi";
/// Largest header accepted, bytes.
const MAX_HEADER: usize = 64 << 20;
/// Most points accepted in one file.
const MAX_POINTS: u64 = 100_000_000;

/// Everything needed to pick a session up again.
#[derive(Clone)]
pub struct Session {
    pub time: f64,
    pub p_star: f64,
    pub bath: BathParams,
    pub bath_state: BathState,
    pub forgiving: bool,
    pub tiring: f32,
    pub regions: Vec<Region>,
    /// The surface's material map, if it has moved.
    pub material: Option<Vec<V2>>,
    pub palette: Vec<Arc<Paint>>,
    pub selected: usize,
    pub paper: Paper,
}

#[derive(Serialize, Deserialize)]
struct Header {
    time: f64,
    p_star: f64,
    bath: BathParams,
    bath_state: BathState,
    forgiving: bool,
    tiring: f32,
    /// Every paint in the file: the palette first, then any paint that is
    /// only on the bath (edited or removed from the palette since).
    paints: Vec<Paint>,
    palette_len: usize,
    selected: usize,
    paper: Paper,
    films: Vec<FilmHeader>,
    /// Nodes across and down of the material map that follows the films.
    #[serde(default)]
    material: Option<[u32; 2]>,
}

#[derive(Serialize, Deserialize)]
struct FilmHeader {
    paint: usize,
    /// Paint volume still floating, cm^3.
    volume: f64,
    eos: FilmEos,
    /// Spreading time, s.
    tau: f64,
    /// The film this one landed in, if any. Always an earlier film.
    parent: Option<u32>,
    points: u32,
    /// Whether it is still a young drop (older files: all are, until they
    /// grow).
    #[serde(default = "yes")]
    young: bool,
}

fn yes() -> bool {
    true
}

/// Shape of the material map this build keeps.
fn material_dims() -> [u32; 2] {
    [(crate::sim::NX + 1) as u32, (crate::sim::NY + 1) as u32]
}

fn io(e: std::io::Error) -> String {
    match e.kind() {
        std::io::ErrorKind::UnexpectedEof => "the file is cut short".into(),
        _ => e.to_string(),
    }
}

fn read_points(r: &mut impl Read, n: usize, buf: &mut Vec<u8>) -> Result<Vec<V2>, String> {
    buf.resize(n * 8, 0);
    r.read_exact(buf).map_err(io)?;
    let pts: Vec<V2> = buf
        .chunks_exact(8)
        .map(|b| V2::new(f32::from_le_bytes([b[0], b[1], b[2], b[3]]), f32::from_le_bytes([b[4], b[5], b[6], b[7]])))
        .collect();
    if pts.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
        return Err("a film has a point that is not a number".into());
    }
    Ok(pts)
}

impl Session {
    /// The bath as the simulation holds it, with the default palette and paper.
    pub fn of(sim: &Simulation) -> Self {
        Session {
            time: sim.time,
            p_star: sim.p_star,
            bath: sim.bath.clone(),
            bath_state: sim.bath_state.clone(),
            forgiving: sim.settings.forgiving,
            tiring: sim.settings.tiring,
            regions: sim.regions.clone(),
            // A map gone bad would make the whole file unreadable (loading
            // refuses one); the surface's grain starts afresh instead.
            material: (!sim.material.is_fresh() && sim.material.pts.iter().all(|p| p.x.is_finite() && p.y.is_finite()))
                .then(|| sim.material.pts.clone()),
            palette: Paint::presets().into_iter().map(Arc::new).collect(),
            selected: 0,
            paper: Paper::default(),
        }
    }

    /// Puts this session's bath into `sim`, replacing what floats there.
    pub fn install(self, sim: &mut Simulation) {
        sim.bath = self.bath;
        sim.settings.forgiving = self.forgiving;
        sim.settings.tiring = self.tiring;
        sim.install(self.regions, self.bath_state, self.p_star, self.material.as_deref());
        sim.time = self.time;
    }

    pub fn write(&self, out: impl Write) -> Result<(), String> {
        let [nx, ny] = material_dims();
        let material = self.material.as_ref().filter(|m| m.len() == nx as usize * ny as usize);
        let mut paints: Vec<Paint> = self.palette.iter().map(|p| (**p).clone()).collect();
        let palette_len = paints.len();
        let mut films = Vec::with_capacity(self.regions.len());
        for r in &self.regions {
            let paint = match paints.iter().position(|p| *p == *r.paint) {
                Some(i) => i,
                None => {
                    paints.push((*r.paint).clone());
                    paints.len() - 1
                }
            };
            films.push(FilmHeader {
                paint,
                volume: r.volume,
                eos: r.eos,
                tau: r.tau,
                parent: (r.parent != NONE).then_some(r.parent),
                points: r.contour.pts.len() as u32,
                young: r.young,
            });
        }
        let header = Header {
            time: self.time,
            p_star: self.p_star,
            bath: self.bath.clone(),
            bath_state: self.bath_state.clone(),
            forgiving: self.forgiving,
            tiring: self.tiring,
            paints,
            palette_len,
            selected: self.selected,
            paper: self.paper,
            films,
            material: material.map(|_| [nx, ny]),
        };
        let json = serde_json::to_vec(&header).map_err(|e| e.to_string())?;

        let mut out = out;
        out.write_all(MAGIC).map_err(io)?;
        out.write_all(&VERSION.to_le_bytes()).map_err(io)?;
        let mut z = ZlibEncoder::new(out, Compression::fast());
        z.write_all(&(json.len() as u32).to_le_bytes()).map_err(io)?;
        z.write_all(&json).map_err(io)?;
        let mut buf = Vec::with_capacity(8 * 4096);
        for list in self.regions.iter().flat_map(|r| [&r.contour.pts, &r.contour.mids]).chain(material) {
            for chunk in list.chunks(4096) {
                buf.clear();
                for p in chunk {
                    buf.extend_from_slice(&p.x.to_le_bytes());
                    buf.extend_from_slice(&p.y.to_le_bytes());
                }
                z.write_all(&buf).map_err(io)?;
            }
        }
        z.finish().map_err(io)?.flush().map_err(io)
    }

    pub fn read(input: impl Read) -> Result<Self, String> {
        let mut input = input;
        let mut head = [0u8; 12];
        input.read_exact(&mut head).map_err(|_| "not a Suminagashi session".to_string())?;
        if head[..8] != MAGIC[..] {
            return Err("not a Suminagashi session".into());
        }
        let version = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
        if version != VERSION {
            return Err(format!("this is a version {version} session; this build reads version {VERSION}"));
        }
        let mut z = ZlibDecoder::new(input);
        let mut len = [0u8; 4];
        z.read_exact(&mut len).map_err(io)?;
        let len = u32::from_le_bytes(len) as usize;
        if len > MAX_HEADER {
            return Err("the session header is damaged".into());
        }
        let mut json = vec![0; len];
        z.read_exact(&mut json).map_err(io)?;
        let h: Header = serde_json::from_slice(&json).map_err(|e| format!("the session header is damaged: {e}"))?;

        if h.palette_len > h.paints.len() {
            return Err("the session's palette is damaged".into());
        }
        let material_len = h.material.map_or(0, |[nx, ny]| nx as u64 * ny as u64);
        let total: u64 = h.films.iter().map(|f| 2 * f.points as u64).sum::<u64>() + material_len;
        if total > MAX_POINTS {
            return Err(format!("the session holds {total} points, more than this build will load"));
        }
        let finite = |x: f64| x.is_finite();
        if !(finite(h.time) && finite(h.p_star) && h.p_star > 0.0 && finite(h.bath_state.gas)) {
            return Err("the session's bath state is damaged".into());
        }
        let paints: Vec<Arc<Paint>> = h.paints.into_iter().map(Arc::new).collect();
        let mut regions = Vec::with_capacity(h.films.len());
        let mut buf = Vec::new();
        for (i, f) in h.films.iter().enumerate() {
            let n = f.points as usize;
            if n < 3 {
                return Err(format!("film {i} has only {n} points"));
            }
            let paint = paints.get(f.paint).cloned().ok_or_else(|| format!("film {i} names a paint that is not in the file"))?;
            let parent = match f.parent {
                None => NONE,
                Some(p) if (p as usize) < i => p,
                Some(_) => return Err(format!("film {i} sits in a film that comes after it")),
            };
            let e = &f.eos;
            if ![f.volume, f.tau, e.n, e.pi_max, e.k, e.a_min].into_iter().all(finite) || f.volume < 0.0 || f.tau <= 0.0 || e.k <= 0.0 {
                return Err(format!("film {i} has damaged chemistry"));
            }
            let pts = read_points(&mut z, n, &mut buf)?;
            let mids = read_points(&mut z, n, &mut buf)?;
            let mut contour = Contour { pts, mids, bbox: Rect::EMPTY };
            contour.update_bbox();
            let area = signed_area(&contour.pts).abs();
            let film = paint.film();
            regions.push(Region {
                contour,
                paint,
                film,
                volume: f.volume,
                eos: f.eos,
                tau: f.tau,
                parent,
                area_poly: area,
                area_vis: area,
                s: 0.0,
                awake: true,
                pinched_at: 0,
                young: f.young,
            });
        }
        let material = match h.material {
            Some(dims) => {
                let m =
                    read_points(&mut z, material_len as usize, &mut buf).map_err(|_| "the session's surface map is damaged".to_string())?;
                // A map of another shape cannot be used; the grain starts afresh.
                (dims == material_dims()).then_some(m)
            }
            None => None,
        };
        if z.read(&mut [0u8; 1]).map_err(io)? != 0 {
            return Err("the session has more points than its films".into());
        }
        let mut palette: Vec<Arc<Paint>> = paints[..h.palette_len].to_vec();
        if palette.is_empty() {
            palette = Paint::presets().into_iter().map(Arc::new).collect();
        }
        Ok(Session {
            time: h.time,
            p_star: h.p_star,
            bath: h.bath,
            bath_state: h.bath_state,
            forgiving: h.forgiving,
            tiring: h.tiring,
            regions,
            material,
            selected: h.selected.min(palette.len() - 1),
            palette,
            paper: h.paper,
        })
    }

    /// Writes the session to `path`; returns the file's size in bytes.
    pub fn save(&self, path: &Path) -> Result<u64, String> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(io)?;
        }
        // Write beside the target and rename, so a failed save never eats the old file.
        let tmp = path.with_extension("sumi-partial");
        let file = std::fs::File::create(&tmp).map_err(io)?;
        let written = self.write(std::io::BufWriter::with_capacity(1 << 20, file));
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        std::fs::rename(&tmp, path).map_err(io)?;
        Ok(std::fs::metadata(path).map_err(io)?.len())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let file = std::fs::File::open(path).map_err(io)?;
        Session::read(std::io::BufReader::with_capacity(1 << 20, file))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::bath::BathKind;
    use crate::sim::paint::{Dispersant, Pigment};
    use crate::sim::{DropRequest, SimInput};

    fn marbled() -> Simulation {
        let mut sim = Simulation::new(BathParams::preset(BathKind::Carrageenan), 3);
        let presets = Paint::presets();
        let mut rng = fastrand::Rng::with_seed(11);
        for k in 0..12 {
            let paint = Arc::new(presets[k % 3].clone());
            let pos = V2::new(10.0 + 30.0 * rng.f32(), 8.0 + 20.0 * rng.f32());
            let input = SimInput { drops: vec![DropRequest { pos, volume_ul: 10.0, paint }], ..Default::default() };
            sim.step(0.05, &input);
            for _ in 0..4 {
                sim.step(0.05, &SimInput::default());
            }
        }
        sim
    }

    #[test]
    fn a_saved_bath_comes_back_exactly() {
        let sim = marbled();
        let mut s = Session::of(&sim);
        // A paint that is on the bath but no longer on the palette.
        s.palette.truncate(2);
        s.selected = 1;
        s.paper = Paper { alum: false, bubbles: true, ..Default::default() };
        let mut bytes = Vec::new();
        s.write(&mut bytes).unwrap();

        let back = Session::read(bytes.as_slice()).unwrap();
        assert_eq!(back.palette.len(), 2);
        assert_eq!(back.selected, 1);
        assert_eq!(back.paper, s.paper);
        assert_eq!(back.regions.len(), sim.regions.len());
        for (a, b) in back.regions.iter().zip(&sim.regions) {
            assert_eq!(a.contour.pts, b.contour.pts);
            assert_eq!(a.contour.mids, b.contour.mids);
            assert_eq!(*a.paint, *b.paint);
            assert_eq!((a.volume, a.tau, a.parent), (b.volume, b.tau, b.parent));
            assert_eq!((a.eos.n, a.eos.pi_max, a.eos.k, a.eos.a_min), (b.eos.n, b.eos.pi_max, b.eos.k, b.eos.a_min));
        }
        assert!(!sim.material.is_fresh());
        assert_eq!(back.material.as_deref(), Some(&sim.material.pts[..]));

        let mut fresh = Simulation::new(BathParams::preset(BathKind::Water), 9);
        back.install(&mut fresh);
        assert_eq!(fresh.time, sim.time);
        assert_eq!(fresh.p_star, sim.p_star);
        assert!((fresh.bath_area - sim.bath_area).abs() < 1e-9, "{} vs {}", fresh.bath_area, sim.bath_area);
        assert_eq!(fresh.bath, sim.bath);
        assert_eq!(fresh.material.pts, sim.material.pts);
        // And it carries on like any other bath.
        let clear = Arc::new(Paint::new(Pigment::clear(), 0.0, Dispersant::PineResin, 0.35));
        let input = SimInput { drops: vec![DropRequest { pos: V2::new(25.0, 17.0), volume_ul: 10.0, paint: clear }], ..Default::default() };
        fresh.step(0.05, &input);
        assert_eq!(fresh.regions.len(), sim.regions.len() + 1);
    }

    #[test]
    fn damaged_files_are_refused_without_panicking() {
        let mut bytes = Vec::new();
        Session::of(&marbled()).write(&mut bytes).unwrap();
        assert!(Session::read(&b"not a session at all"[..]).is_err());
        assert!(Session::read(&bytes[..bytes.len() / 2]).is_err());
        let mut wrong = bytes.clone();
        wrong[8] = 9;
        let err = Session::read(wrong.as_slice()).err().expect("a version 9 file was read");
        assert!(err.contains("version 9"), "{err}");
        // Flip bytes all through the compressed stream.
        for k in (12..bytes.len()).step_by(bytes.len() / 50) {
            let mut bad = bytes.clone();
            bad[k] ^= 0x5a;
            let _ = Session::read(bad.as_slice());
        }
    }
}

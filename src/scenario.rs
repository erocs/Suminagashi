//! Scripted sessions at the tray, run without a window:
//! `suminagashi --scenario <name> --out <file.png> [--size WxH]`.
//! They exercise the whole pipeline and leave a picture to look at.

use crate::print::{self, Paper, Print};
use crate::render::headless::Headless;
use crate::render::{Camera, Scene};
use crate::session::Session;
use crate::sim::bath::{BathKind, BathParams};
use crate::sim::geom::V2;
use crate::sim::paint::{Dispersant, Paint};
use crate::sim::pinch::Pinched;
use crate::sim::tools::{self, CombSpec, Heading, Layout, Pipettes, ToolRun};
use crate::sim::{DropRequest, SimEvent, SimInput, Simulation, Stats, WindBlob, tray_size};
use std::sync::Arc;
use std::time::Instant;

pub const NAMES: [&str; 11] =
    ["rings", "row-rings", "ring-rings", "breath", "battal", "gelgit-comb", "bouquet", "spiral", "round-rect", "sink", "pale"];

const DT: f32 = 1.0 / 60.0;

struct Script {
    sim: Simulation,
    rng: fastrand::Rng,
    frames: u32,
    sim_ms: f64,
    max_ms: f32,
    sank: Vec<String>,
    /// Summed per-stage times (prep, raster, flow, advect, tidy, total) and step counts.
    prof: [f64; 7],
    flow_steps: u64,
    substeps: u64,
    /// The slowest frame: its index and the simulation's own breakdown.
    worst: (u32, Stats),
    pinched: Pinched,
    ms_pinch: f64,
}

fn preset(name: &str) -> Paint {
    Paint::presets().into_iter().find(|p| p.pigment.name == name).unwrap_or_else(|| panic!("no paint preset {name}"))
}

fn dosed(name: &str, dose: f32) -> Arc<Paint> {
    let mut p = preset(name);
    p.dose = dose;
    Arc::new(p)
}

impl Script {
    fn new(bath: BathKind, seed: u64) -> Self {
        Script {
            sim: Simulation::new(BathParams::preset(bath), seed),
            rng: fastrand::Rng::with_seed(seed),
            frames: 0,
            sim_ms: 0.0,
            max_ms: 0.0,
            sank: Vec::new(),
            prof: [0.0; 7],
            flow_steps: 0,
            substeps: 0,
            worst: (0, Stats::default()),
            pinched: Pinched::default(),
            ms_pinch: 0.0,
        }
    }

    fn step(&mut self, input: &SimInput) {
        let t = Instant::now();
        self.sim.step(DT, input);
        let ms = t.elapsed().as_secs_f32() * 1000.0;
        self.sim_ms += ms as f64;
        let st = &self.sim.stats;
        if ms > self.max_ms {
            self.max_ms = ms;
            self.worst = (self.frames, st.clone());
        }
        if !st.quiet {
            for (acc, x) in
                self.prof.iter_mut().zip([st.ms_prep, st.ms_raster, st.ms_flow, st.ms_advect, st.ms_texture, st.ms_tidy, st.ms_total])
            {
                *acc += x as f64;
            }
            self.flow_steps += st.flow_steps as u64;
            let p = &st.pinched;
            self.pinched.checked += p.checked;
            self.pinched.cut += p.cut;
            self.pinched.pieces += p.pieces;
            self.pinched.dropped += p.dropped;
            self.pinched.released += p.released;
            self.pinched.refused += p.refused;
            self.ms_pinch += st.ms_pinch as f64;
            self.substeps += st.substeps as u64;
        }
        self.frames += 1;
        for e in self.sim.drain_events() {
            if let SimEvent::Sank { reason, .. } = e {
                self.sank.push(reason.explain());
            }
        }
    }

    fn wait(&mut self, secs: f32) {
        for _ in 0..(secs / DT).round() as u32 {
            self.step(&SimInput::default());
        }
    }

    fn drop(&mut self, pos: V2, volume_ul: f32, paint: &Arc<Paint>) {
        self.drops(&[pos], volume_ul, paint);
    }

    /// Drops from several pipettes at once.
    fn drops(&mut self, at: &[V2], volume_ul: f32, paint: &Arc<Paint>) {
        let drops = at.iter().map(|&pos| DropRequest { pos, volume_ul, paint: paint.clone() }).collect();
        self.step(&SimInput { drops, ..Default::default() });
    }

    /// Flicks the brush `flicks` times at random spots over the tray, a frame
    /// apart, each spraying `per` drops.
    fn sprinkle(&mut self, paint: &Arc<Paint>, flicks: usize, per: usize, mean_ul: f32) {
        let tray = tray_size();
        for _ in 0..flicks {
            let c = V2::new(3.0 + self.rng.f32() * (tray.x - 6.0), 3.0 + self.rng.f32() * (tray.y - 6.0));
            let drops = tools::sprinkle(&mut self.rng, c, 2.5, per, mean_ul)
                .into_iter()
                .filter(|(p, _)| p.x > 0.5 && p.y > 0.5 && p.x < tray.x - 0.5 && p.y < tray.y - 0.5)
                .map(|(pos, volume_ul)| DropRequest { pos, volume_ul, paint: paint.clone() })
                .collect();
            self.step(&SimInput { drops, ..Default::default() });
        }
    }

    fn tool(&mut self, mut run: ToolRun) {
        let tray = tray_size();
        while !run.done() {
            let tines = run.frame(DT, tray);
            self.step(&SimInput { tines, ..Default::default() });
        }
    }

    /// Breath across the surface: a patch of moving air from `a` to `b`.
    fn breathe(&mut self, a: V2, b: V2, secs: f32, accel: f32, radius: f32) {
        let n = (secs / DT).round().max(1.0) as u32;
        let dir = (b - a).norm();
        for k in 0..n {
            let pos = a.lerp(b, (k as f32 + 0.5) / n as f32);
            let wind = vec![WindBlob { pos, accel: dir * accel, radius }];
            self.step(&SimInput { wind, ..Default::default() });
        }
    }
}

fn rings(s: &mut Script) {
    let sumi = Arc::new(preset("Sumi"));
    let clear = Arc::new(preset("Clear"));
    let centers = [V2::new(25.0, 17.5), V2::new(12.0, 10.0), V2::new(37.0, 25.0)];
    for (k, &c) in centers.iter().enumerate() {
        let rounds = [16, 9, 7][k];
        for _ in 0..rounds {
            s.drop(c, 3.0, &sumi);
            s.wait(0.3);
            s.drop(c, 3.0, &clear);
            s.wait(0.3);
        }
    }
    s.wait(1.0);
}

/// Drips `ink` then `clear` from every pipette at `tips`, `rounds` times.
fn alternate(s: &mut Script, tips: &[V2], ink: &Arc<Paint>, clear: &Arc<Paint>, rounds: usize) {
    for _ in 0..rounds {
        s.drops(tips, 3.0, ink);
        s.wait(0.3);
        s.drops(tips, 3.0, clear);
        s.wait(0.3);
    }
    s.wait(1.0);
}

fn battal(s: &mut Script) {
    // Each colour carries more gall than the one before, so it opens up and
    // squeezes the earlier colours into veins.
    s.sprinkle(&dosed("Red earth", 0.2), 14, 6, 14.0);
    s.wait(1.5);
    s.sprinkle(&dosed("Yellow ochre", 0.4), 11, 5, 12.0);
    s.wait(1.5);
    s.sprinkle(&dosed("Indigo", 0.7), 9, 4, 10.0);
    s.wait(3.0);
}

fn gelgit(s: &mut Script, heading: Heading, pitch: f32) {
    let speed = s.sim.bath.tool_speed * 0.8;
    s.tool(tools::gelgit(tray_size(), pitch, 1.0, heading, speed, 0.1));
}

fn comb(s: &mut Script, spec: CombSpec, heading: Heading) {
    let speed = s.sim.bath.tool_speed * 0.6;
    s.tool(tools::comb_pass(tray_size(), 0.8, heading, speed, spec));
}

fn script(name: &str) -> Result<Script, String> {
    Ok(match name {
        "rings" => {
            let mut s = Script::new(BathKind::Water, 1);
            rings(&mut s);
            s
        }
        "row-rings" => {
            // Five pipettes in a row, alternating sumi and clear: the ring sets
            // grow into each other and flatten where they meet.
            let mut s = Script::new(BathKind::Water, 7);
            let sumi = Arc::new(preset("Sumi"));
            let clear = Arc::new(preset("Clear"));
            let tips = Pipettes { count: 5, gap: 8.5, ..Default::default() }.tips(tray_size() * 0.5);
            alternate(&mut s, &tips, &sumi, &clear, 12);
            s
        }
        "ring-rings" => {
            // Six pipettes around a ring and one in its middle: the middle set
            // presses the ring's sets into petals.
            let mut s = Script::new(BathKind::Water, 8);
            let sumi = Arc::new(preset("Sumi"));
            let clear = Arc::new(preset("Clear"));
            let set = Pipettes { count: 6, layout: Layout::Ring, radius: 8.0, angle: 90.0, middle: true, ..Default::default() };
            alternate(&mut s, &set.tips(tray_size() * 0.5), &sumi, &clear, 10);
            s
        }
        "breath" => {
            let mut s = Script::new(BathKind::Water, 2);
            rings(&mut s);
            s.breathe(V2::new(14.0, 17.5), V2::new(34.0, 19.0), 1.2, 40.0, 2.5);
            s.wait(2.0);
            s
        }
        "battal" => {
            let mut s = Script::new(BathKind::Carrageenan, 3);
            battal(&mut s);
            s
        }
        "gelgit-comb" => {
            let mut s = Script::new(BathKind::Carrageenan, 4);
            battal(&mut s);
            gelgit(&mut s, Heading::Right, 2.5);
            comb(&mut s, CombSpec { spacing: 2.0, ..Default::default() }, Heading::Down);
            s.wait(1.0);
            s
        }
        "bouquet" => {
            let mut s = Script::new(BathKind::Carrageenan, 5);
            battal(&mut s);
            gelgit(&mut s, Heading::Right, 2.5);
            gelgit(&mut s, Heading::Down, 2.5);
            comb(&mut s, CombSpec { spacing: 2.2, wave_amp: 1.1, wave_len: 7.0, ..Default::default() }, Heading::Right);
            s.wait(1.0);
            s
        }
        "spiral" => {
            let mut s = Script::new(BathKind::Carrageenan, 6);
            battal(&mut s);
            let speed = s.sim.bath.tool_speed * 0.8;
            s.tool(ToolRun::strokes(tools::spiral_path(tray_size(), 2.5, 1.5, 1.0), speed, 0.1));
            s.wait(1.0);
            s
        }
        "round-rect" => {
            let mut s = Script::new(BathKind::Carrageenan, 6);
            battal(&mut s);
            let speed = s.sim.bath.tool_speed * 0.8;
            s.tool(ToolRun::stylus(tools::round_rect_path(tray_size(), 2.5, 1.5, 1.0), speed, 0.1));
            s.wait(1.0);
            s
        }
        "sink" => {
            let mut s = Script::new(BathKind::Carrageenan, 6);
            s.sprinkle(&dosed("Zinc white", 0.9), 24, 6, 14.0);
            s.wait(1.0);
            let weak = Arc::new(Paint::new(preset("Red earth").pigment, 0.6, Dispersant::None, 0.0));
            for k in 0..5 {
                s.drop(V2::new(10.0 + 7.5 * k as f32, 17.5), 15.0, &weak);
            }
            s.wait(0.5);
            s
        }
        "pale" => {
            // The same watery red with more and more Photo-Flo, one drop
            // each on a clean bath: the more gall, the further a drop races
            // out, until the film is too thin to hold together and breaks
            // into pinholes, then washes out pale.
            let mut s = Script::new(BathKind::Carrageenan, 7);
            for (k, dose) in [0.25, 0.4, 0.55, 0.7, 1.2].into_iter().enumerate() {
                let p = Arc::new(Paint::new(preset("Red earth").pigment, 0.2, Dispersant::PhotoFlo, dose));
                s.drop(V2::new(6.0 + 9.5 * k as f32, 17.5), 4.0, &p);
            }
            s.wait(5.0);
            s
        }
        _ => return Err(format!("unknown scenario {name:?}; try one of {}", NAMES.join(", "))),
    })
}

/// Where to write a scenario's results.
pub struct Outputs {
    /// The bath, as PNG.
    pub bath: String,
    pub size: [u32; 2],
    /// A print lifted from the bath at the end, as PNG.
    pub print: Option<String>,
    pub print_width: u32,
    pub paper: Paper,
    /// The same print as SVG.
    pub svg: Option<String>,
    /// The final bath as a session file.
    pub save: Option<String>,
}

/// Where the bath to render comes from.
pub enum Source {
    /// A scripted scenario, run from a fresh bath.
    Script(String),
    /// A saved session file.
    Session(String),
}

impl Source {
    /// A short name for default output files.
    pub fn stem(&self) -> String {
        match self {
            Source::Script(name) => name.clone(),
            Source::Session(path) => std::path::Path::new(path).file_stem().map_or("session".into(), |s| s.to_string_lossy().into_owned()),
        }
    }
}

fn create_parent(path: &str) -> Result<(), String> {
    match std::path::Path::new(path).parent() {
        Some(dir) if !dir.as_os_str().is_empty() => std::fs::create_dir_all(dir).map_err(|e| e.to_string()),
        _ => Ok(()),
    }
}

pub fn run(source: &Source, outs: &Outputs) -> Result<(), String> {
    let sim = match source {
        Source::Script(name) => run_script(name)?,
        Source::Session(path) => {
            let t = Instant::now();
            let s = Session::load(std::path::Path::new(path)).map_err(|e| format!("reading {path}: {e}"))?;
            let mut sim = Simulation::new(s.bath.clone(), 1);
            s.install(&mut sim);
            println!(
                "loaded {path} in {:.1?}: {} films, {} vertices, coverage {:.0}%, P* {:.2} mN/m",
                t.elapsed(),
                sim.regions.len(),
                sim.vertex_count(),
                sim.coverage() * 100.0,
                sim.p_star
            );
            sim
        }
    };
    let sim = &sim;
    if let Some(path) = &outs.save {
        let t = Instant::now();
        let bytes = Session::of(sim).save(std::path::Path::new(path)).map_err(|e| format!("writing {path}: {e}"))?;
        println!("  session {:.1} MB in {:.1?} -> {path}", bytes as f64 / 1e6, t.elapsed());
    }
    render(sim, outs)
}

fn run_script(name: &str) -> Result<Simulation, String> {
    let t0 = Instant::now();
    let s = script(name)?;
    let sim = &s.sim;
    println!(
        "{name}: {} frames ({:.1} s of bath time) in {:.1?}; sim {:.1} ms/frame avg, {:.1} max",
        s.frames,
        sim.time,
        t0.elapsed(),
        s.sim_ms / s.frames.max(1) as f64,
        s.max_ms
    );
    println!(
        "  {} films, {} vertices, coverage {:.0}%, P* {:.2} mN/m",
        sim.regions.len(),
        sim.vertex_count(),
        sim.coverage() * 100.0,
        sim.p_star
    );
    let f = s.frames.max(1) as f64;
    println!(
        "  per frame: prep {:.2}, raster {:.2}, flow {:.2} ({:.2} steps), advect {:.2} ({:.2} substeps), texture {:.2}, tidy {:.2} of {:.2} ms\n  worst frame #{}: {:?}",
        s.prof[0] / f,
        s.prof[1] / f,
        s.prof[2] / f,
        s.flow_steps as f64 / f,
        s.prof[3] / f,
        s.substeps as f64 / f,
        s.prof[4] / f,
        s.prof[5] / f,
        s.prof[6] / f,
        s.worst.0,
        s.worst.1
    );
    let p = &s.pinched;
    println!(
        "  pinching: {} checks, {} films cut into {} pieces, {} dropped, {} left whole, {:.2} ms/frame avg",
        p.checked,
        p.cut,
        p.pieces,
        p.dropped,
        p.refused,
        s.ms_pinch / f
    );
    let holed: Vec<String> = sim
        .regions
        .iter()
        .filter(|r| r.pinholes() > 0.0)
        .map(|r| format!("{:.0}% at {:.2} µm", r.pinholes() * 100.0, r.thickness() * 1e4))
        .collect();
    if !holed.is_empty() {
        println!("  {} films spread too thin and broke into pinholes: {}", holed.len(), holed.join(", "));
    }
    if !s.sank.is_empty() {
        println!("  {} drops sank, e.g. {}", s.sank.len(), s.sank[0]);
    }
    Ok(s.sim)
}

fn render(sim: &Simulation, outs: &Outputs) -> Result<(), String> {
    let (out, size) = (outs.bath.as_str(), outs.size);
    let mut gpu = Headless::new()?;
    let mut scene = Scene::default();
    scene.build(sim, sim.bath.colour);
    scene.sheen = true;
    let camera = Camera::fit(size, 0.02 * size[0] as f32);
    let t = Instant::now();
    let img = gpu.draw(&scene, &camera)?;
    create_parent(out)?;
    img.save(out).map_err(|e| format!("writing {out}: {e}"))?;
    println!("  rendered {}x{} with {}x MSAA in {:.1?} -> {out}", size[0], size[1], gpu.renderer.msaa.samples, t.elapsed());

    if outs.print.is_none() && outs.svg.is_none() {
        return Ok(());
    }
    let paper = outs.paper;
    let mut scene = Scene::default();
    scene.build(sim, paper.colour);
    let p = Print { scene: Arc::new(scene), paper, seed: 1 };
    if let Some(path) = &outs.print {
        let t = Instant::now();
        let img = print::render(&gpu.device, &gpu.queue, &mut gpu.renderer, &p, outs.print_width)?;
        let drawn = t.elapsed();
        create_parent(path)?;
        img.save(path).map_err(|e| format!("writing {path}: {e}"))?;
        println!("  print {}x{} drawn in {drawn:.1?}, saved in {:.1?} -> {path}", img.width(), img.height(), t.elapsed() - drawn);
    }
    if let Some(path) = &outs.svg {
        let t = Instant::now();
        let doc = print::svg::svg(&p);
        create_parent(path)?;
        std::fs::write(path, &doc).map_err(|e| format!("writing {path}: {e}"))?;
        println!("  svg {:.1} MB in {:.1?} -> {path}", doc.len() as f64 / 1e6, t.elapsed());
    }
    Ok(())
}

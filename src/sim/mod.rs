//! The marbling simulation: floating ink films, surface chemistry and the
//! bath's surface flow.
//!
//! Every film is a closed contour that is only ever moved by a smooth,
//! injective flow, so films never overlap and never blend. The films push on
//! each other through one shared surface pressure; the pressure balance sets
//! how fast each film grows or shrinks, and that growth is imposed exactly as
//! the divergence of the bath's surface flow. Tools act by moving the fluid.

pub mod bath;
pub mod contour;
pub mod eos;
pub mod flow;
pub mod geom;
pub mod jaffer;
pub mod material;
pub mod nearfield;
pub mod paint;
pub mod pinch;
pub mod poisson;
pub mod raster;
pub mod region;
pub mod tools;

use bath::{BathParams, BathState, GAS_PER_SURFACTANT, P_FRESH};
use contour::{Contour, RefineParams, signed_area};
use eos::{BATH_MIN_AREA, FilmEos, Member, balance};
use flow::{FlowGrid, FlowParams, Tine};
use geom::V2;
use material::MaterialMap;
use nearfield::NearField;
use paint::Paint;
use pinch::{Pinched, pinch_regions};
use raster::{NONE, RasterScratch, rasterize};
use rayon::prelude::*;
use region::{Region, update_visible_areas};
use std::sync::Arc;
use std::time::Instant;
use tools::Drafts;

pub const NX: usize = 512;
pub const NY: usize = 360;
pub const TRAY_W: f32 = 50.0;
/// Grid cell size, cm.
pub const H: f32 = TRAY_W / NX as f32;
pub const TRAY_H: f32 = H * NY as f32;

const TILE: usize = 16;
const MIN_DT: f32 = 2.0e-4;
/// A film whose surroundings move less than this in a flow step sleeps, cm.
const STILL: f32 = 2.0e-6;
/// Width of the soft layer at each wall, cm.
const WALL_SOFT: f32 = 1.5e-3;
/// Time constant of the open bath's own relaxation, s.
const BATH_TAU: f64 = 0.05;
/// Fraction of the landing footprint that is incompressible paint.
const HARD_CORE: f64 = 0.7;
/// Share of its push a drop keeps however tired the bath, so that a
/// forgiving drop still floats.
const TIRED_KEEP: f64 = 0.1;
/// Threads narrower than this are pinched off, cm: below the contour
/// tolerance their shape is no longer tracked, and well below a printed
/// pixel.
pub const PINCH_WIDTH: f32 = 0.002;

pub fn tray_size() -> V2 {
    V2::new(TRAY_W, TRAY_H)
}

pub fn tray_area() -> f64 {
    TRAY_W as f64 * TRAY_H as f64
}

#[inline]
fn soft_axis(x: f32, w: f32) -> f32 {
    let d = WALL_SOFT;
    if x < d {
        d * (x / d - 1.0).exp()
    } else if x > w - d {
        w - d * ((w - x) / d - 1.0).exp()
    } else {
        x
    }
}

/// Keeps points inside the tray without ever merging two of them: a smooth,
/// strictly monotone squeeze of the last `WALL_SOFT` before each wall.
/// Unlike clamping, it cannot make two curves cross.
#[inline]
fn soft_wall(p: V2) -> V2 {
    V2::new(soft_axis(p.x, TRAY_W), soft_axis(p.y, TRAY_H))
}

/// Where in texture space drop `k`'s fresh paint starts: far from every
/// other drop's, so no two drops show the same grain.
fn grain_offset(k: u32) -> V2 {
    let mut h = k.wrapping_mul(0x9e37_79b9) ^ 0x85eb_ca6b;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    let a = (h & 0xffff) as f32 / 65535.0;
    let b = (h >> 16) as f32 / 65535.0;
    V2::new(200.0 * a - 100.0, 200.0 * b - 100.0)
}

#[derive(Clone)]
pub struct DropRequest {
    pub pos: V2,
    pub volume_ul: f32,
    pub paint: Arc<Paint>,
}

/// A tine's path during one frame.
#[derive(Clone, Copy, Debug)]
pub struct TineMove {
    pub p0: V2,
    pub p1: V2,
    pub radius: f32,
}

/// A patch of moving air (breath or a fan), as an acceleration of the surface.
#[derive(Clone, Copy, Debug)]
pub struct WindBlob {
    pub pos: V2,
    pub accel: V2,
    pub radius: f32,
}

#[derive(Clone, Default)]
pub struct SimInput {
    pub drops: Vec<DropRequest>,
    pub tines: Vec<TineMove>,
    pub wind: Vec<WindBlob>,
}

impl SimInput {
    pub fn is_empty(&self) -> bool {
        self.drops.is_empty() && self.tines.is_empty() && self.wind.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SinkReason {
    /// The bath's surface pressure beats what the drop can push; `tired` of
    /// it is from dispersant dissolved in the water.
    Crowded { landing: f32, bath: f32, tired: f32 },
    /// The drop cannot thin out enough for the bath to hold it up.
    TooThick { float_fraction: f32 },
}

impl SinkReason {
    pub fn explain(&self) -> String {
        match *self {
            SinkReason::Crowded { landing, bath, tired } if tired >= 0.5 * bath => format!(
                "Sank: the bath is tired ({bath:.1} mN/m, {tired:.1} of it from dispersant dissolved in the water) and this paint can only push {landing:.1}. Add dispersant or skim the bath."
            ),
            SinkReason::Crowded { landing, bath, .. } => {
                format!("Sank: the surface is crowded ({bath:.1} mN/m) and this paint can only push {landing:.1}. Add dispersant.")
            }
            SinkReason::TooThick { float_fraction } => format!(
                "Sank: too thick to float here (only {:.0}% would stay up). Thin it with water or add dispersant.",
                float_fraction * 100.0
            ),
        }
    }
}

#[derive(Clone, Debug)]
pub enum SimEvent {
    Landed { pos: V2, sank_fraction: f32 },
    Sank { pos: V2, reason: SinkReason },
}

#[derive(Clone, Debug)]
pub struct Settings {
    /// No sinking and no partial sinking.
    pub forgiving: bool,
    /// Speed at which the drops' spare dispersant dissolves into the bath
    /// and tires it (1 = real).
    pub tiring: f32,
    pub refine: RefineParams,
    /// Skip contours that sit in still water.
    pub sleep: bool,
    /// Threads of a film narrower than this are pinched off, cm (0: never).
    pub pinch: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { forgiving: false, tiring: 1.0, refine: RefineParams::default(), sleep: true, pinch: PINCH_WIDTH }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Contour substeps this frame.
    pub substeps: u32,
    /// Flow solves this frame.
    pub flow_steps: u32,
    pub vertices: usize,
    pub awake: usize,
    pub ms_raster: f32,
    pub ms_flow: f32,
    pub ms_advect: f32,
    /// Carrying the surface's texture: labelling the nodes and the map.
    pub ms_texture: f32,
    /// Landing drops and the quiet check, before any solve.
    pub ms_prep: f32,
    /// Decimation, pinching and area bookkeeping after the substeps.
    pub ms_tidy: f32,
    /// Pinching threads off, part of `ms_tidy`.
    pub ms_pinch: f32,
    pub pinched: Pinched,
    pub ms_total: f32,
    pub quiet: bool,
}

/// What a drop would do if it landed now.
#[derive(Clone, Copy, Debug)]
pub struct DropPlan {
    pub volume: f64,
    pub eos: FilmEos,
    pub tau: f64,
    pub r_land: f32,
    /// Radius it would settle to at the current surface pressure.
    pub r_settle: f32,
    pub sank_fraction: f32,
    pub sinks: Option<SinkReason>,
}

/// Predicts drops from a copy of the bath's state.
#[derive(Clone, Debug)]
pub struct Planner {
    pub bath: BathParams,
    pub forgiving: bool,
    pub p_star: f64,
    /// How tired the bath is, mN/m: see `BathState::tired`.
    pub tired: f64,
}

impl Planner {
    /// Predicts what a drop of `paint` would do at the current pressure.
    pub fn plan(&self, paint: &Paint, volume_ul: f32) -> DropPlan {
        let film = paint.film();
        let v_ul = (volume_ul * film.volume_mult).max(0.05) as f64;
        let n = v_ul * film.n_per_ul as f64;
        let mut v = v_ul * 1e-3;
        let p = self.p_star.max(1e-6);
        let r_of = |v: f64| (3.0 * v / std::f64::consts::TAU).cbrt();
        let eos_of = |v: f64, pi_max: f64| {
            let r0 = r_of(v);
            FilmEos { n, pi_max, k: film.k as f64, a_min: HARD_CORE * std::f64::consts::PI * r0 * r0 }
        };
        let a_land = |v: f64| std::f64::consts::PI * r_of(v).powi(2);
        let landing = eos_of(v, film.pi_max as f64).pressure(a_land(v));
        // A tired bath has already brought the tension part of the way to
        // the floor this drop could take it to, so it has that much less to
        // push with. (Forgiving drops keep a little, so they still float.)
        let tired = self.tired;
        let pi_max = (film.pi_max as f64 - tired).max(TIRED_KEEP * film.pi_max as f64);
        let mut eos = eos_of(v, pi_max);
        let mut sinks = None;
        let mut sank_fraction = 0.0f32;
        if !self.forgiving {
            if landing - tired <= p {
                sinks = Some(SinkReason::Crowded { landing: landing as f32, bath: (p + tired) as f32, tired: tired as f32 });
            } else {
                let a_soft = eos.a_eq(p);
                let h_max = self.bath.h_max as f64;
                if v / a_soft > h_max {
                    let v_float = h_max * a_soft;
                    let frac = (v_float / v) as f32;
                    if frac < 0.08 {
                        sinks = Some(SinkReason::TooThick { float_fraction: frac });
                    } else {
                        sank_fraction = 1.0 - frac;
                        v = v_float;
                        eos = eos_of(v, pi_max);
                    }
                }
            }
        }
        let r_settle = (eos.a_eq(p) / std::f64::consts::PI).sqrt() as f32;
        DropPlan {
            volume: v,
            eos,
            tau: self.bath.tau as f64 * film.tau_mult as f64,
            r_land: r_of(v) as f32,
            r_settle,
            sank_fraction,
            sinks,
        }
    }
}

#[derive(Clone)]
pub struct Snapshot {
    regions: Vec<Region>,
    bath_state: BathState,
    p_star: f64,
    /// The surface's material map, unless it was still at rest.
    material: Option<Vec<V2>>,
}

impl Snapshot {
    /// Rough memory held, bytes.
    pub fn bytes(&self) -> usize {
        let films: usize =
            self.regions.iter().map(|r| 2 * r.contour.pts.len() * std::mem::size_of::<V2>() + std::mem::size_of::<Region>()).sum();
        films + self.material.as_ref().map_or(0, |m| m.len() * std::mem::size_of::<V2>())
    }
}

pub struct Simulation {
    pub regions: Vec<Region>,
    pub bath: BathParams,
    pub bath_state: BathState,
    pub settings: Settings,
    pub time: f64,
    /// Shared surface pressure, mN/m.
    pub p_star: f64,
    /// Open bath area, cm^2.
    pub bath_area: f64,
    pub stats: Stats,
    /// Bumped whenever any contour changed.
    pub generation: u64,
    /// Where each bit of the surface's paint came from, for drawing grain.
    pub material: MaterialMap,
    /// Drops landed so far, for seeding each one's grain.
    drops_landed: u32,
    events: Vec<SimEvent>,
    flow: FlowGrid,
    near: NearField,
    ids: Vec<u32>,
    /// The film over every material-map node, as of the map's last update,
    /// and scratch for the next labelling.
    node_ids: Vec<u32>,
    node_ids_next: Vec<u32>,
    /// Whether `node_ids` still matches the contours.
    node_ids_ok: bool,
    bath_cells: usize,
    s_grid: Vec<f32>,
    s_cell: Vec<f32>,
    raster: RasterScratch,
    dt_hint: f32,
    quiet_time: f32,
    drafts: Drafts,
}

impl Simulation {
    pub fn new(bath: BathParams, seed: u64) -> Self {
        Simulation {
            regions: Vec::new(),
            bath,
            bath_state: BathState::fresh(tray_area()),
            settings: Settings::default(),
            time: 0.0,
            p_star: P_FRESH,
            bath_area: tray_area(),
            stats: Stats::default(),
            generation: 1,
            material: MaterialMap::new(NX, NY, H),
            drops_landed: 0,
            events: Vec::new(),
            flow: FlowGrid::new(NX, NY, H),
            near: NearField::new(TRAY_W, TRAY_H, 1.5 * H),
            ids: vec![NONE; NX * NY],
            node_ids: vec![NONE; (NX + 1) * (NY + 1)],
            node_ids_next: vec![NONE; (NX + 1) * (NY + 1)],
            node_ids_ok: true,
            bath_cells: NX * NY,
            s_grid: vec![0.0; NX * NY],
            s_cell: Vec::new(),
            raster: RasterScratch::default(),
            dt_hint: 1.0 / 120.0,
            quiet_time: 0.0,
            drafts: Drafts::new(seed),
        }
    }

    /// Skims the bath clean: removes every film and all contamination.
    pub fn skim(&mut self) {
        self.regions.clear();
        self.bath_state = BathState::fresh(tray_area());
        self.p_star = P_FRESH;
        self.bath_area = tray_area();
        self.flow.clear();
        self.near.set(Vec::new());
        self.material.reset();
        self.node_ids_ok = false;
        self.generation += 1;
    }

    /// Lays paper on the bath and lifts it: every film goes with the sheet.
    /// What dissolved into the bath stays behind.
    pub fn lift(&mut self) {
        let bath_state = self.bath_state.clone();
        self.skim();
        self.p_star = bath_state.gas / tray_area();
        self.bath_state = bath_state;
    }

    pub fn drain_events(&mut self) -> Vec<SimEvent> {
        std::mem::take(&mut self.events)
    }

    pub fn coverage(&self) -> f64 {
        1.0 - self.bath_area / tray_area()
    }

    pub fn vertex_count(&self) -> usize {
        self.regions.iter().map(|r| r.contour.pts.len()).sum()
    }

    /// Topmost region containing `p`, or `NONE`.
    pub fn region_at(&self, p: V2) -> u32 {
        for (i, r) in self.regions.iter().enumerate().rev() {
            if r.contour.contains(p) {
                return i as u32;
            }
        }
        NONE
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            regions: self.regions.clone(),
            bath_state: self.bath_state.clone(),
            p_star: self.p_star,
            material: (!self.material.is_fresh()).then(|| self.material.pts.clone()),
        }
    }

    pub fn restore(&mut self, s: &Snapshot) {
        self.install(s.regions.clone(), s.bath_state.clone(), s.p_star, s.material.as_deref());
    }

    /// Replaces the films and the bath's surface state. The bath starts
    /// still. Without a material map (or with one of the wrong size) the
    /// surface's grain starts afresh.
    pub fn install(&mut self, regions: Vec<Region>, bath_state: BathState, p_star: f64, material: Option<&[V2]>) {
        self.regions = regions;
        self.bath_state = bath_state;
        self.p_star = p_star;
        if !material.is_some_and(|m| self.material.set(m)) {
            self.material.reset();
        }
        self.flow.clear();
        self.near.set(Vec::new());
        self.node_ids_ok = false;
        self.bath_area = update_visible_areas(&mut self.regions, tray_area());
        self.generation += 1;
    }

    /// What the UI needs to predict drops without the simulation.
    pub fn planner(&self) -> Planner {
        Planner { bath: self.bath.clone(), forgiving: self.settings.forgiving, p_star: self.p_star, tired: self.bath_state.tired() }
    }

    /// Lands a batch of drops. Each drop opens its landing disc with the exact
    /// area-preserving push of Lu and Jaffer; all pushes of a batch are applied
    /// to the existing contours in one pass.
    fn land_batch(&mut self, drops: &[DropRequest]) -> bool {
        let mut plans: Vec<(V2, DropPlan, Arc<Paint>)> = Vec::new();
        let planner = self.planner();
        for d in drops {
            let plan = planner.plan(&d.paint, d.volume_ul);
            // The dispersant its film can't hold dissolves into the bath,
            // floating or not.
            let film = d.paint.film();
            let spare = (d.volume_ul * film.volume_mult).max(0.05) as f64 * film.spare_per_ul as f64;
            self.bath_state.spare(spare, film.desorb);
            let m = plan.r_land + 4.0 * WALL_SOFT;
            let pos = V2::new(d.pos.x.clamp(m, TRAY_W - m), d.pos.y.clamp(m, TRAY_H - m));
            match plan.sinks {
                Some(reason) => self.events.push(SimEvent::Sank { pos, reason }),
                None => {
                    self.events.push(SimEvent::Landed { pos, sank_fraction: plan.sank_fraction });
                    plans.push((pos, plan, d.paint.clone()));
                }
            }
        }
        if plans.is_empty() {
            return false;
        }
        let rp = self.settings.refine;
        for (c, plan, paint) in plans {
            let r = plan.r_land;
            let parent = self.region_at(c);
            let map = |p: V2| soft_wall(jaffer::drop_push(p, c, r));
            self.regions.par_iter_mut().for_each(|reg| {
                reg.contour.push_refine(c, r, &map, &rp);
                reg.contour.update_bbox();
                reg.area_poly = signed_area(&reg.contour.pts).abs();
                reg.awake = true;
            });
            // The push leaves every old edge at least `r - tol/2` from `c`;
            // the new outline sits wholly inside `r - tol`, so they never touch.
            self.material.drop(c, r, grain_offset(self.drops_landed), (plan.r_settle / r).max(1.0));
            self.drops_landed = self.drops_landed.wrapping_add(1);
            let contour = Contour::circle(c, r - rp.tol, rp.tol);
            let area = signed_area(&contour.pts).abs();
            let film = paint.film();
            self.regions.push(Region {
                contour,
                paint,
                film,
                volume: plan.volume,
                eos: plan.eos,
                tau: plan.tau,
                parent,
                area_poly: area,
                area_vis: area,
                s: 0.0,
                awake: true,
                pinched_at: 0,
                young: true,
            });
        }
        self.bath_area = update_visible_areas(&mut self.regions, tray_area());
        self.node_ids_ok = false;
        self.generation += 1;
        true
    }

    fn members(&self) -> Vec<Member> {
        self.regions.iter().map(|r| Member { eos: r.eos, area: r.area_vis, tau: r.tau }).collect()
    }

    /// Solves the pressure balance for a step of `dt` and turns it into the
    /// divergence field the flow must realise.
    fn set_rates(&mut self, dt: f32) {
        let members = self.members();
        let bal = balance(&members, self.bath_state.gas, self.bath_area, BATH_TAU, tray_area(), dt as f64);
        self.p_star = bal.p_star;
        let s_b = ((bal.bath_area / self.bath_area.max(BATH_MIN_AREA)).ln() / dt as f64) as f32;
        let n = self.regions.len();
        self.s_cell.resize(n, 0.0);
        let mut sources = Vec::new();
        for i in 0..n {
            let r = &self.regions[i];
            let s_i = ((bal.areas[i] / r.area_vis.max(r.eos.a_min)).ln() / dt as f64) as f32;
            let base = if r.parent == NONE { s_b } else { self.s_cell[r.parent as usize] };
            let radius = (r.area_poly / std::f64::consts::PI).sqrt() as f32;
            let ramp = ((5.0 * H - radius) / (2.0 * H)).clamp(0.0, 1.0);
            let mut youth = if r.young { ramp } else { 0.0 };
            if youth > 0.0 {
                let q = youth * (s_i - base) * r.area_vis as f32;
                // Its correction counts only where it moves things more than
                // a sleeping film may move; one too weak for that anywhere
                // is left to the grid.
                match self.near.source(r.contour.bbox.center(), q, radius.max(0.25 * H), STILL / dt) {
                    Some(src) => sources.push(src),
                    None => youth = 0.0,
                }
            }
            self.s_cell[i] = base + (1.0 - youth) * (s_i - base);
            self.regions[i].s = s_i;
            if ramp == 0.0 {
                self.regions[i].young = false;
            }
        }
        self.near.set(sources);

        let s_cell = &self.s_cell;
        self.s_grid.par_iter_mut().zip(self.ids.par_iter()).for_each(|(s, &id)| {
            *s = if id == NONE { s_b } else { s_cell[id as usize] };
        });
        self.near.splat(&mut self.s_grid, NX, NY, H);
        // The grid cells only approximate the film areas; put the mismatch
        // where nobody can see it (the open bath) so the films' own rates are
        // exact.
        let row_sums: Vec<f64> = self.s_grid.par_chunks(NX).map(|row| row.iter().map(|&x| x as f64).sum()).collect();
        let total: f64 = row_sums.iter().sum();
        let ids = &self.ids;
        if self.bath_cells * 50 >= NX * NY {
            let d = (total / self.bath_cells as f64) as f32;
            self.s_grid.par_iter_mut().zip(ids.par_iter()).for_each(|(s, &id)| {
                if id == NONE {
                    *s -= d;
                }
            });
        } else {
            let d = (total / (NX * NY) as f64) as f32;
            self.s_grid.par_iter_mut().for_each(|s| *s -= d);
        }
    }

    fn refresh_areas(&mut self) {
        self.bath_area = update_visible_areas(&mut self.regions, tray_area());
    }

    fn rasterize(&mut self) {
        let refs: Vec<&[V2]> = self.regions.iter().map(|r| r.contour.pts.as_slice()).collect();
        rasterize(&refs, V2::ZERO, H, NX, NY, &mut self.ids, &mut self.raster);
        self.bath_cells = self.ids.par_iter().filter(|&&id| id == NONE).count();
    }

    /// Labels every material-map node with the film over it, into
    /// `node_ids_next` or, for `now`, into `node_ids`.
    fn label_nodes(&mut self, now: bool) {
        let refs: Vec<&[V2]> = self.regions.iter().map(|r| r.contour.pts.as_slice()).collect();
        let out = if now { &mut self.node_ids } else { &mut self.node_ids_next };
        // Cells centred on the nodes.
        rasterize(&refs, V2::new(-0.5 * H, -0.5 * H), H, NX + 1, NY + 1, out, &mut self.raster);
        if now {
            self.node_ids_ok = true;
        }
    }

    /// Advects every region that sees motion by `dt` through the current
    /// (frozen) field. `tiles` holds the field's largest face speed per tile;
    /// a region whose tiles all stay at or below `still` sleeps.
    fn advect(&mut self, dt: f32, tiles: &[f32], still: f32) {
        let tw = NX.div_ceil(TILE);
        let th = NY.div_ceil(TILE);
        let tile_w = TILE as f32 * H;
        let flow = &self.flow;
        let near = &self.near;
        let rp = self.settings.refine;
        let sleep = self.settings.sleep;
        let vel = |p: V2| flow.sample(p) + near.correction(p);
        let map = |p: V2| {
            let u1 = vel(p);
            let u2 = vel(p + u1 * (0.5 * dt));
            soft_wall(p + u2 * dt)
        };
        self.regions.par_iter_mut().for_each(|r| {
            let b = r.contour.bbox.expand(H);
            let tx0 = ((b.min.x / tile_w).floor().max(0.0) as usize).min(tw - 1);
            let tx1 = ((b.max.x / tile_w).floor().max(0.0) as usize).min(tw - 1);
            let ty0 = ((b.min.y / tile_w).floor().max(0.0) as usize).min(th - 1);
            let ty1 = ((b.max.y / tile_w).floor().max(0.0) as usize).min(th - 1);
            let mut m = 0.0f32;
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    m = m.max(tiles[ty * tw + tx]);
                }
            }
            if sleep && m <= still && !near.touches(b.min, b.max) {
                return;
            }
            r.awake = true;
            r.contour.advect_refine(&map, &rp);
            r.contour.update_bbox();
            r.area_poly = signed_area(&r.contour.pts).abs();
        });
    }

    /// Advances the simulation by one frame.
    pub fn step(&mut self, frame_dt: f32, input: &SimInput) {
        let t_start = Instant::now();
        let frame_dt = frame_dt.clamp(1e-4, 0.1);
        for r in self.regions.iter_mut() {
            r.awake = false;
        }
        let landed = self.land_batch(&input.drops);
        self.refresh_areas();
        self.bath_state.dissolve(frame_dt as f64, self.settings.tiring as f64);

        // Decide whether anything is moving enough to need a solve this frame.
        let forcing = !input.tines.is_empty() || !input.wind.is_empty() || self.bath.drafts > 0.0;
        let mut quiet = false;
        if !forcing && !landed {
            let members = self.members();
            let bal = balance(&members, self.bath_state.gas, self.bath_area, BATH_TAU, tray_area(), frame_dt as f64);
            let mut rate = ((bal.bath_area / self.bath_area.max(BATH_MIN_AREA)).ln().abs()) * (self.bath_area / tray_area());
            for (m, &a) in members.iter().zip(&bal.areas) {
                rate = rate.max((a / m.area.max(m.eos.a_min)).ln().abs());
            }
            let rate = rate / frame_dt as f64;
            quiet = rate < 2e-3 && self.flow.max_speed() < 2e-3;
        }
        let dt_total = if quiet {
            self.quiet_time += frame_dt;
            if self.quiet_time < 0.25 {
                self.stats.quiet = true;
                self.stats.substeps = 0;
                self.time += frame_dt as f64;
                return;
            }
            std::mem::take(&mut self.quiet_time)
        } else {
            self.quiet_time = 0.0;
            frame_dt
        };

        let ms_prep = t_start.elapsed().as_secs_f32() * 1000.0;
        let t_r = Instant::now();
        self.rasterize();
        if !self.node_ids_ok {
            self.label_nodes(true);
        }
        let ms_raster = t_r.elapsed().as_secs_f32() * 1000.0;

        // The flow is solved in steps that move the fluid (and any tine) at
        // most ~1.5 cells. The contours then cross each step's frozen field in
        // as many substeps as injectivity needs: `dt |grad u| <= 0.45` keeps
        // every substep's map one-to-one, so no two outlines can cross.
        let params = FlowParams { nu: self.bath.nu, beta: self.bath.beta, advect: self.bath.inertial };
        let tine_speed = input.tines.iter().map(|m| m.p0.dist(m.p1) / dt_total).fold(0.0f32, f32::max);
        let mut t = 0.0f32;
        let mut dt_try = self.dt_hint.min(1.5 * H / tine_speed.max(1e-6)).min(dt_total);
        let mut substeps = 0;
        let mut flow_steps = 0;
        let mut ms_flow = 0.0;
        let mut ms_advect = 0.0;
        let mut ms_texture = 0.0;
        while t < dt_total - 1e-6 {
            let mut dt = dt_try.min(dt_total - t);
            if dt_total - t - dt < 0.3 * dt {
                dt = dt_total - t;
            }
            let t_f = Instant::now();
            self.refresh_areas();
            self.set_rates(dt);
            let frac = (t + 0.5 * dt) / dt_total;
            let tines: Vec<Tine> =
                input.tines.iter().map(|m| Tine { pos: m.p0.lerp(m.p1, frac), vel: (m.p1 - m.p0) / dt_total, radius: m.radius }).collect();
            let now = self.time as f32 + t;
            let drafts = &self.drafts;
            let strength = self.bath.drafts;
            let wind = &input.wind;
            let force = |p: V2| -> V2 {
                let mut f = if strength > 0.0 { drafts.accel(p, now) * strength } else { V2::ZERO };
                for w in wind {
                    let d2 = p.dist2(w.pos);
                    let r2 = w.radius * w.radius;
                    if d2 < 9.0 * r2 {
                        f += w.accel * (-d2 / (2.0 * r2)).exp();
                    }
                }
                f
            };
            let use_force = strength > 0.0 || !wind.is_empty();
            let force_ref: Option<&(dyn Fn(V2) -> V2 + Sync)> = if use_force { Some(&force) } else { None };
            self.flow.step(dt, &params, &tines, force_ref, &self.s_grid);
            flow_steps += 1;
            let survey = self.flow.survey(TILE);
            let grad = survey.grad + self.near.max_gradient();
            let speed = survey.speed + self.near.max_speed();
            let n = ((dt * grad / 0.45).max(dt * speed / (1.5 * H)).ceil() as u32).max(1);
            ms_flow += t_f.elapsed().as_secs_f32() * 1000.0;

            let t_a = Instant::now();
            let dc = dt / n as f32;
            // Regions whose surroundings move less than `STILL` this step sleep.
            let tiles = survey.tiles;
            let still = STILL / dt;
            for _ in 0..n {
                self.advect(dc, &tiles, still);
            }
            // The surface's texture follows, each node reading only from its
            // own film: the labels before the step and after it.
            ms_advect += t_a.elapsed().as_secs_f32() * 1000.0;
            let t_m = Instant::now();
            if speed * dt > 1e-6 {
                self.label_nodes(false);
                self.material.advect(|p| self.flow.sample(p) + self.near.correction(p), dt, n, &self.node_ids, &self.node_ids_next);
                std::mem::swap(&mut self.node_ids, &mut self.node_ids_next);
            }
            ms_texture += t_m.elapsed().as_secs_f32() * 1000.0;
            substeps += n;
            t += dt;
            let limit = 1.5 * H / speed.max(tine_speed).max(1e-6);
            dt_try = limit.min(dt * 2.0).max(MIN_DT);
        }
        self.dt_hint = dt_try.min(1.0 / 30.0);

        let t_t = Instant::now();
        let rp = self.settings.refine;
        let mut awake = 0;
        self.regions.par_iter_mut().for_each(|r| {
            if r.awake {
                r.contour.decimate(&rp);
                r.contour.update_bbox();
                r.area_poly = signed_area(&r.contour.pts).abs();
            }
        });
        for r in &self.regions {
            if r.awake {
                awake += 1;
            }
        }
        let t_p = Instant::now();
        let pinched = if awake > 0 { pinch_regions(&mut self.regions, self.settings.pinch) } else { Pinched::default() };
        if pinched.changed() {
            self.bath_state.gas += pinched.released * GAS_PER_SURFACTANT;
            self.node_ids_ok = false;
        }
        let ms_pinch = t_p.elapsed().as_secs_f32() * 1000.0;
        if awake > 0 {
            self.generation += 1;
        }
        self.refresh_areas();
        self.time += dt_total as f64;
        self.stats = Stats {
            substeps,
            flow_steps,
            vertices: self.vertex_count(),
            awake,
            ms_raster,
            ms_flow,
            ms_advect,
            ms_texture,
            ms_prep,
            ms_tidy: t_t.elapsed().as_secs_f32() * 1000.0,
            ms_pinch,
            pinched,
            ms_total: t_start.elapsed().as_secs_f32() * 1000.0,
            quiet,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bath::BathKind;

    fn paint(i: usize) -> Arc<Paint> {
        Arc::new(Paint::presets()[i].clone())
    }

    fn drop(sim: &mut Simulation, pos: V2, ul: f32, p: &Arc<Paint>) {
        let input = SimInput { drops: vec![DropRequest { pos, volume_ul: ul, paint: p.clone() }], ..Default::default() };
        sim.step(1.0 / 60.0, &input);
    }

    fn run(sim: &mut Simulation, secs: f32) {
        let n = (secs * 60.0) as usize;
        for _ in 0..n {
            sim.step(1.0 / 60.0, &SimInput::default());
        }
    }

    #[test]
    fn single_drop_spreads_to_equilibrium_area() {
        let mut sim = Simulation::new(BathParams::preset(BathKind::Carrageenan), 1);
        let p = paint(0);
        let plan = sim.planner().plan(&p, 20.0);
        drop(&mut sim, V2::new(25.0, 17.5), 20.0, &p);
        run(&mut sim, 8.0);
        let r = &sim.regions[0];
        let want = std::f64::consts::PI * (plan.r_settle as f64).powi(2);
        // The pressure rises a little as the bath shrinks, so the drop
        // settles slightly below the fresh-bath prediction.
        assert!(r.area_vis < want * 1.01 && r.area_vis > want * 0.85, "{} vs {}", r.area_vis, want);
        let p_film = r.pressure();
        assert!((p_film - sim.p_star).abs() / sim.p_star < 0.02, "film {} vs P* {}", p_film, sim.p_star);
    }

    /// Prints how the material map stretches across one spreading drop, from
    /// landing to rest: the texture should stay linear inside the film (equal
    /// stretch at every radius), however fast the drop opens.
    /// `cargo test --release diagnose_material_stretch -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn diagnose_material_stretch() {
        let mut sim = Simulation::new(BathParams::preset(BathKind::Carrageenan), 1);
        let p = Arc::new(Paint::new(paint::Paint::presets()[2].pigment.clone(), 0.2, paint::Dispersant::PhotoFlo, 0.7));
        let c = V2::new(25.0, 17.5);
        let plan = sim.planner().plan(&p, 4.0);
        drop(&mut sim, c, 4.0, &p);
        let stretch = |sim: &Simulation, q: V2| {
            let e = 0.05;
            let dx = (sim.material.sample(q + V2::new(e, 0.0)) - sim.material.sample(q - V2::new(e, 0.0))).len() / (2.0 * e);
            let dy = (sim.material.sample(q + V2::new(0.0, e)) - sim.material.sample(q - V2::new(0.0, e))).len() / (2.0 * e);
            (dx, dy)
        };
        println!("r_settle {}", plan.r_settle);
        for k in 0..12 {
            let r = &sim.regions[0];
            let rad = (r.area_vis / std::f64::consts::PI).sqrt() as f32;
            let row: Vec<String> = [0.0f32, 0.2, 0.5, 0.8]
                .iter()
                .map(|f| {
                    let (a, b) = stretch(&sim, c + V2::new(f * rad, 0.0));
                    format!("{a:.2}/{b:.2}")
                })
                .collect();
            println!("t={:.2} radius {rad:.2}: {}", sim.time, row.join("  "));
            let m0 = sim.material.sample(c);
            let prof: Vec<String> = (1..=10)
                .map(|i| {
                    let q = c + V2::new(rad * i as f32 / 10.0, 0.0);
                    format!("{:.2}", (sim.material.sample(q) - m0).len())
                })
                .collect();
            let (lo, hi) = r.contour.pts.iter().fold((f32::MAX, 0.0f32), |(a, b), p| (a.min(p.dist(c)), b.max(p.dist(c))));
            println!("    texture radius along +x at 0.1R..R: {}   contour r {lo:.2}..{hi:.2}", prof.join(" "));
            run(&mut sim, if k < 8 { 0.05 } else { 1.0 });
        }
    }

    #[test]
    fn spreading_matches_closed_form_rings() {
        // Concentric rings are pushed by a central drop exactly like the
        // closed-form drop map: a ring of radius rho reaches sqrt(rho^2 + R^2).
        let mut sim = Simulation::new(BathParams::preset(BathKind::Kitre), 2);
        let c = V2::new(25.0, 17.5);
        let clear = Arc::new(Paint::new(paint::Pigment::clear(), 0.0, paint::Dispersant::None, 0.0));
        // Inert ring films: each keeps its own (annular) area exactly, so only
        // the new drop changes area.
        for (k, rho) in [6.0f32, 4.5, 3.0].into_iter().enumerate() {
            let mut r = Contour::circle(c, rho, 0.001);
            r.update_bbox();
            let a = signed_area(&r.pts).abs();
            sim.regions.push(Region {
                contour: r,
                paint: clear.clone(),
                film: clear.film(),
                volume: 1e-3,
                eos: FilmEos { n: 0.0, pi_max: 0.0, k: 1.0, a_min: 0.0 },
                tau: 1e9,
                parent: if k == 0 { NONE } else { k as u32 - 1 },
                area_poly: a,
                area_vis: a,
                s: 0.0,
                awake: true,
                pinched_at: 0,
                young: false,
            });
        }
        sim.bath_area = update_visible_areas(&mut sim.regions, tray_area());
        for r in sim.regions.iter_mut() {
            r.eos.a_min = r.area_vis;
        }
        sim.settings.tiring = 0.0;
        sim.settings.forgiving = true;
        let before: Vec<f64> = sim.regions.iter().map(|r| r.area_poly).collect();
        let p = paint(1);
        drop(&mut sim, c, 25.0, &p);
        run(&mut sim, 2.5);
        let grown = sim.regions[3].area_poly;
        for (i, &a0) in before.iter().enumerate() {
            let want = a0 + grown;
            let got = sim.regions[i].area_poly;
            assert!((got - want).abs() / want < 0.005, "ring {i}: {got} vs {want}");
            // Still round.
            let r = &sim.regions[i].contour;
            let rad: Vec<f32> = r.pts.iter().map(|q| q.dist(c)).collect();
            let mean = rad.iter().sum::<f32>() / rad.len() as f32;
            let dev = rad.iter().map(|x| (x - mean).abs()).fold(0.0f32, f32::max);
            assert!(dev / mean < 0.03, "ring {i} out of round by {}", dev / mean);
        }
    }

    #[test]
    fn area_is_conserved_over_many_drops() {
        let mut sim = Simulation::new(BathParams::preset(BathKind::Carrageenan), 3);
        sim.settings.forgiving = true;
        let mut rng = fastrand::Rng::with_seed(5);
        let paints: Vec<_> = (0..4).map(paint).collect();
        for k in 0..200 {
            let pos = V2::new(2.0 + rng.f32() * 46.0, 2.0 + rng.f32() * 31.0);
            let input = SimInput {
                drops: vec![DropRequest { pos, volume_ul: 2.0 + rng.f32() * 6.0, paint: paints[k % 4].clone() }],
                ..Default::default()
            };
            sim.step(1.0 / 60.0, &input);
            sim.step(1.0 / 60.0, &SimInput::default());
        }
        // A fresh drop starts about five e-folds from equilibrium, so give the
        // last ones about 5 tau to settle.
        run(&mut sim, 6.0);
        let vis: f64 = sim.regions.iter().map(|r| r.area_vis).sum::<f64>() + sim.bath_area;
        assert!((vis - tray_area()).abs() / tray_area() < 1e-6, "{vis}");
        assert_no_deep_crossings(&sim);
        // Settled films obey the pressure balance: no film far from P*.
        let mut bad = Vec::new();
        for (i, r) in sim.regions.iter().enumerate() {
            let p = r.pressure();
            if (p - sim.p_star).abs() / sim.p_star >= 0.1 {
                let cells = sim.ids.iter().filter(|&&id| id == i as u32).count();
                bad.push(format!(
                    "film {i} at {p:.4} vs {:.4}: vis {:.5} poly {:.5} a_min {:.5} a_eq {:.5} cells {cells} ({:.5} cm2) parent {} s {:.4} verts {} tau {:.3} expected gap {:.3}",
                    sim.p_star, r.area_vis, r.area_poly, r.eos.a_min, r.eos.a_eq(sim.p_star), cells as f32 * H * H, r.parent as i64, r.s, r.contour.pts.len(), r.tau, (r.eos.a_eq(sim.p_star) / r.area_vis).ln()
                ));
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    #[test]
    fn weak_paint_sinks_on_crowded_bath_strong_paint_floats() {
        let mut sim = Simulation::new(BathParams::preset(BathKind::Carrageenan), 4);
        // Crowd the bath.
        let strong = paint(6);
        let mut rng = fastrand::Rng::with_seed(9);
        for _ in 0..30 {
            let drops = (0..10)
                .map(|_| DropRequest {
                    pos: V2::new(2.0 + rng.f32() * 46.0, 2.0 + rng.f32() * 31.0),
                    volume_ul: 40.0,
                    paint: strong.clone(),
                })
                .collect();
            sim.step(1.0 / 60.0, &SimInput { drops, ..Default::default() });
        }
        run(&mut sim, 3.0);
        assert!(sim.p_star > 2.5, "bath not crowded: {}", sim.p_star);
        sim.drain_events();
        let mut weak = Paint::presets()[0].clone();
        weak.dispersant = paint::Dispersant::None;
        weak.dose = 0.0;
        let weak = Arc::new(weak);
        drop(&mut sim, V2::new(25.0, 17.0), 10.0, &weak);
        let ev = sim.drain_events();
        assert!(matches!(ev[0], SimEvent::Sank { .. }), "{ev:?}");
        let mut stronger = Paint::presets()[0].clone();
        stronger.dispersant = paint::Dispersant::PhotoFlo;
        stronger.dose = 0.9;
        drop(&mut sim, V2::new(25.0, 17.0), 10.0, &Arc::new(stronger));
        let ev = sim.drain_events();
        assert!(matches!(ev[0], SimEvent::Landed { .. }), "{ev:?}");
    }

    #[test]
    fn combing_never_creates_crossings() {
        let mut sim = Simulation::new(BathParams::preset(BathKind::Carrageenan), 6);
        let mut rng = fastrand::Rng::with_seed(13);
        let paints: Vec<_> = (0..4).map(paint).collect();
        for k in 0..24 {
            let pos = V2::new(2.0 + rng.f32() * 12.0, 2.0 + rng.f32() * 9.0);
            drop(&mut sim, pos, 6.0, &paints[k % 4]);
        }
        run(&mut sim, 2.0);
        assert_no_deep_crossings(&sim);
        // Gel-git with a stylus over that corner, then a comb pass across it.
        let tray = tray_size();
        let speed = 16.0;
        let dt = 1.0 / 60.0;
        let mut rake = tools::gelgit(V2::new(16.0, 13.0), 2.5, 1.5, tools::Heading::Right, speed, 0.1);
        while !rake.done() {
            let tines = rake.frame(dt, tray);
            sim.step(dt, &SimInput { tines, ..Default::default() });
        }
        assert_no_deep_crossings(&sim);
        let spec = tools::CombSpec { spacing: 2.5, ..Default::default() };
        let mut comb = tools::comb_pass(V2::new(16.0, 13.0), 1.0, tools::Heading::Right, speed, spec);
        while !comb.done() {
            let tines = comb.frame(dt, tray);
            sim.step(dt, &SimInput { tines, ..Default::default() });
        }
        run(&mut sim, 1.0);
        assert_no_deep_crossings(&sim);
        let vis: f64 = sim.regions.iter().map(|r| r.area_vis).sum::<f64>() + sim.bath_area;
        assert!((vis - tray_area()).abs() / tray_area() < 1e-6);
    }

    /// Outlines may graze where films are pressed into contact (every chord is
    /// within `tol` of its true curve, so two curves closer than that can have
    /// chords that cross slightly), but the true curves never cross, so no
    /// crossing may go deeper than two tolerances.
    fn assert_no_deep_crossings(sim: &Simulation) {
        let tol = sim.settings.refine.tol;
        let worst = crossing_depths(sim).into_iter().fold(0.0f32, f32::max);
        assert!(worst < 2.0 * tol, "{}", depth_histogram(sim));
    }

    /// How far each crossing pokes through: the smallest distance from any of
    /// the four endpoints to the other segment.
    fn crossing_depths(sim: &Simulation) -> Vec<f32> {
        let refs: Vec<&[V2]> = sim.regions.iter().map(|r| r.contour.pts.as_slice()).collect();
        let seg = |(c, e): (u32, u32)| {
            let p = refs[c as usize];
            (p[e as usize], p[(e as usize + 1) % p.len()])
        };
        contour::find_crossings(&refs, 0.2)
            .into_iter()
            .map(|(e1, e2)| {
                let (a, b) = seg(e1);
                let (c, d) = seg(e2);
                contour::point_segment_dist(c, a, b)
                    .min(contour::point_segment_dist(d, a, b))
                    .min(contour::point_segment_dist(a, c, d))
                    .min(contour::point_segment_dist(b, c, d))
            })
            .collect()
    }

    fn depth_histogram(sim: &Simulation) -> String {
        let tol = sim.settings.refine.tol;
        let d = crossing_depths(sim);
        let mut bins = [0usize; 6];
        for x in &d {
            let k = ((x / tol).log2() + 3.0).clamp(0.0, 5.0) as usize;
            bins[k] += 1;
        }
        let worst = d.iter().cloned().fold(0.0f32, f32::max);
        format!("{} crossings, worst {:.2} tol, bins(<tol/4,<tol/2,<tol,<2tol,<4tol,more) {:?}", d.len(), worst / tol, bins)
    }

    fn report_crossings(sim: &Simulation) {
        eprintln!("  {}", depth_histogram(sim));
        let refs: Vec<&[V2]> = sim.regions.iter().map(|r| r.contour.pts.as_slice()).collect();
        let x = contour::find_crossings(&refs, 0.2);
        let mut pairs = std::collections::BTreeMap::new();
        for ((a, ea), (b, eb)) in &x {
            *pairs.entry((*a, *b)).or_insert(0) += 1;
            let _ = (ea, eb);
        }
        eprintln!("{} crossings in {} pairs", x.len(), pairs.len());
        for ((a, b), n) in pairs.iter().take(25) {
            let ra = &sim.regions[*a as usize];
            let rb = &sim.regions[*b as usize];
            let e = x.iter().find(|((c, _), (d, _))| c == a && d == b).unwrap();
            let pt = refs[*a as usize][(e.0).1 as usize];
            let edge = refs[*a as usize][(e.0).1 as usize].dist(refs[*a as usize][((e.0).1 as usize + 1) % refs[*a as usize].len()]);
            eprintln!(
                "  {a}(par {}) x {b}(par {}): {n} at ({:.3},{:.3}) edge {:.4} | a vis {:.4} min {:.4} w {:.5} | b vis {:.4} min {:.4} w {:.5}",
                ra.parent as i64,
                rb.parent as i64,
                pt.x,
                pt.y,
                edge,
                ra.area_vis,
                ra.eos.a_min,
                ra.area_vis / ra.contour.perimeter(),
                rb.area_vis,
                rb.eos.a_min,
                rb.area_vis / rb.contour.perimeter()
            );
        }
    }

    /// Timing and contact report for a long gel-git over a crowded corner:
    /// `cargo test --release diagnose_gelgit -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn diagnose_gelgit() {
        let mut sim = Simulation::new(BathParams::preset(BathKind::Carrageenan), 6);
        let mut rng = fastrand::Rng::with_seed(13);
        let paints: Vec<_> = (0..4).map(paint).collect();
        for k in 0..40 {
            let pos = V2::new(2.0 + rng.f32() * 20.0, 2.0 + rng.f32() * 15.0);
            drop(&mut sim, pos, 6.0, &paints[k % 4]);
        }
        run(&mut sim, 2.0);
        eprintln!("after drops: {} verts, P* {:.3}", sim.vertex_count(), sim.p_star);
        report_crossings(&sim);
        let speed = 16.0;
        let dt = 1.0 / 60.0;
        let mut rake = tools::gelgit(V2::new(24.0, 19.0), 3.0, 2.0, tools::Heading::Right, speed, 0.1);
        let mut frame = 0;
        let t0 = Instant::now();
        while !rake.done() {
            let tines = rake.frame(dt, tray_size());
            sim.step(dt, &SimInput { tines, ..Default::default() });
            frame += 1;
            if frame % 30 == 0 {
                let st = &sim.stats;
                eprintln!(
                    "frame {frame}: {} verts, substeps {} flow {} ms {:.1} (raster {:.1} flow {:.1} adv {:.1})",
                    st.vertices, st.substeps, st.flow_steps, st.ms_total, st.ms_raster, st.ms_flow, st.ms_advect
                );
                eprintln!("  {}", depth_histogram(&sim));
            }
        }
        eprintln!("gelgit took {:?} for {frame} frames", t0.elapsed());
        report_crossings(&sim);
    }

    #[test]
    fn drop_spreads_on_its_time_constant() {
        // A film relaxes in log-area toward its equilibrium at P*:
        // ln(A_eq/A) decays like exp(-t/tau). The bath resists a little while
        // it is being compressed, so allow a modest lag.
        let mut sim = Simulation::new(BathParams::preset(BathKind::Carrageenan), 1);
        let p = paint(3);
        let born = sim.time;
        drop(&mut sim, V2::new(25.0, 17.5), 4.0, &p);
        let r = &sim.regions[0];
        let g0 = (r.eos.a_eq(sim.p_star) / r.area_vis).ln();
        assert!(g0 > 3.0, "a fresh drop starts far from equilibrium: {g0}");
        run(&mut sim, 2.0);
        let r = &sim.regions[0];
        let t = sim.time - born;
        let g = (r.eos.a_eq(sim.p_star) / r.area_vis).ln();
        let want = g0 * (-t / r.tau).exp();
        assert!(g > 0.95 * want && g < 1.15 * want, "gap {g} vs {want} after {t} s");
    }

    #[test]
    fn deterministic() {
        let go = || {
            let mut sim = Simulation::new(BathParams::preset(BathKind::Water), 7);
            let p = paint(9);
            for k in 0..10 {
                drop(&mut sim, V2::new(20.0 + k as f32 * 0.3, 15.0), 5.0, &p);
            }
            run(&mut sim, 1.0);
            sim.regions.iter().flat_map(|r| r.contour.pts.clone()).collect::<Vec<V2>>()
        };
        assert_eq!(go(), go());
    }
}

#[cfg(test)]
mod sitting {
    use super::*;
    use bath::BathKind;
    use paint::{Dispersant, Pigment};

    fn ring_of_rings(sim: &mut Simulation, inks: [usize; 2]) {
        let tips: Vec<V2> = (0..6)
            .map(|k| {
                let a = k as f32 / 6.0 * std::f32::consts::TAU;
                V2::new(25.0 + 8.0 * a.cos(), 17.5 + 8.0 * a.sin())
            })
            .chain([V2::new(25.0, 17.5)])
            .collect();
        for round in 0..6 {
            let p = Arc::new(Paint::presets()[inks[round % 2]].clone());
            let drops = tips.iter().map(|&pos| DropRequest { pos, volume_ul: 3.0, paint: p.clone() }).collect();
            sim.step(1.0 / 60.0, &SimInput { drops, ..Default::default() });
            for _ in 0..18 {
                sim.step(1.0 / 60.0, &SimInput::default());
            }
        }
    }

    #[test]
    fn a_pattern_left_alone_keeps_its_shape() {
        // Films keep the dispersant that holds them open: a bath tiring
        // around them must not squeeze them back into threads.
        let mut sim = Simulation::new(BathParams::preset(BathKind::Carrageenan), 1);
        sim.settings.tiring = 4.0;
        ring_of_rings(&mut sim, [0, 2]);
        for _ in 0..200 {
            sim.step(0.1, &SimInput::default());
        }
        let settled: Vec<f64> = sim.regions.iter().map(|r| r.area_vis).collect();
        for _ in 0..3000 {
            sim.step(0.1, &SimInput::default());
        }
        assert!(sim.bath_state.tired() > 0.05, "the spare gall never tired the bath: {}", sim.bath_state.tired());
        for (i, (r, a)) in sim.regions.iter().zip(&settled).enumerate() {
            assert!((r.area_vis / a - 1.0).abs() < 0.03, "film {i} went from {a:.3} to {:.3} cm2 sitting still", r.area_vis);
        }
    }

    #[test]
    fn a_tired_bath_gives_new_drops_less_push() {
        let mut sim = Simulation::new(BathParams::preset(BathKind::Carrageenan), 1);
        let gall = Paint::presets()[0].clone();
        let fresh = sim.planner().plan(&gall, 3.0);
        sim.bath_state.dissolved = bath::TIRED_HALF;
        let planner = sim.planner();
        assert!((planner.tired - 3.0).abs() < 1e-9, "tired {}", planner.tired);
        let tired = planner.plan(&gall, 3.0);
        assert!(tired.sinks.is_none());
        assert!(tired.r_settle < 0.95 * fresh.r_settle, "{} vs {} fresh", tired.r_settle, fresh.r_settle);
        let plain = Paint::new(Pigment { binder: 0.0, ..gall.pigment.clone() }, 0.5, Dispersant::None, 0.0);
        match planner.plan(&plain, 3.0).sinks {
            Some(SinkReason::Crowded { tired, .. }) => assert!(tired > 2.9),
            other => panic!("plain paint floated on a tired bath: {other:?}"),
        }
        sim.skim();
        assert_eq!(sim.planner().tired, 0.0);
    }
}
